use super::{
  checkpoint::{Architecture, Checkpoint},
  experts,
  network::{parameters, Network, Parameters, FILTER},
  Family, Graph, Mode,
};
use crate::deploy::{
  onnx,
  rk1828::{layers::Request, packed, Worker},
};
use onnx_protobuf::{ModelProto, ValueInfoProto};
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{
  collections::BTreeMap,
  fs::{self, File},
  io::{BufWriter, Write},
  path::Path,
};

struct Export<'a> {
  worker: &'a mut Worker,
  c: Architecture,
  ck: Checkpoint,
  output: &'a Path,
  fixture: bool,
  precision: Option<&'a str>,
  cores: usize,
}

fn shapes(ports: &[ValueInfoProto]) -> BTreeMap<&str, Vec<i64>> {
  ports
    .iter()
    .map(|p| {
      let axes = &p.type_.tensor_type().shape.dim;
      (
        p.name.as_str(),
        axes.iter().map(|d| d.dim_value()).collect(),
      )
    })
    .collect()
}

fn ports(ports: &[ValueInfoProto]) -> Vec<Value> {
  ports
    .iter()
    .map(|p| json!([p.name,{"dtype":"float16"}]))
    .collect()
}

impl Export<'_> {
  fn write(&mut self, child: &str, model: ModelProto, pair: Option<&Value>) -> Result<()> {
    let directory = self.output.join(child);
    if !child.is_empty() {
      fs::create_dir(&directory)?;
    }
    let source = directory.join(if pair.is_some() {
      "model.onnx"
    } else {
      "step.onnx"
    });
    onnx::save(&model, &source)?;
    let Some(precision) = self.precision else {
      return Ok(());
    };
    let config = super::super::export::run(json!({"action":"config","cores":self.cores,
      "precision":precision,"dynamic_input":pair}))?;
    let request = json!({"source":source.canonicalize()?,"directory":directory.canonicalize()?,
       "config":config,"inputs":ports(&model.graph.input),"outputs":ports(&model.graph.output),
       "quantize":true,"verbose":false});
    drop(model);
    self.worker.convert(request)?;
    Ok(())
  }

  fn tables(&self, capacity: usize) -> Result<Value> {
    if self.fixture {
      return Err("Embedding tables require a complete checkpoint".into());
    }
    let c = &self.c;
    let tables = &c.profile["tables"];
    fs::create_dir(self.output)?;
    for (name, width) in tables.as_object().ok_or("Missing dense tables")? {
      self.ck.table(
        &format!("{name}.weight"),
        [c.vocabulary, serde_json::from_value(width.clone())?],
        &self.output.join(format!("{name}.bf16")),
      )?;
    }
    for (kind, index) in c.profile["rotary"]
      .as_object()
      .ok_or("Missing rotary types")?
    {
      let layer = c.family.layer(serde_json::from_value(index.clone())?)?;
      let rotary = c.rotary(&layer)?;
      let mut file = BufWriter::new(File::create_new(self.output.join(format!("{kind}.f16")))?);
      for position in 0..capacity {
        for v in rotary.row(position) {
          file.write_all(&half::f16::from_f32(v).to_le_bytes())?;
        }
      }
      file.flush()?;
    }
    Ok(json!({"capacity":capacity,"tables":tables,"vocabulary":c.vocabulary}))
  }

  fn io(&mut self, part: &str, slices: usize, rows: usize) -> Result<Value> {
    let c = &self.c;
    let mut info = json!({"model":c.config["model_type"],"part":part,"hidden_size":c.width,
      "num_experts":c.config["num_experts"],"fixture":self.fixture,
      "precision":self.precision,"cores":self.cores});
    let mut params = Parameters::new();
    let model = if part == "ple" {
      let width = c.ple();
      if width == 0 {
        return Err("Only Gemma4-E4B has a PLE table".into());
      }
      let shape = [width * c.family.dimensions().layers, c.width];
      for (name, dims) in [
        ("per_layer_model_projection.weight", shape.as_slice()),
        ("per_layer_projection_norm.weight", &[width]),
      ] {
        params.insert(name.into(), self.ck.tensor(name, dims)?);
      }
      info["rows"] = json!(rows);
      Network::new(c, &params, rows).ple()?
    } else {
      let index: usize = part
        .strip_prefix("head")
        .ok_or("Unknown dense component")?
        .parse()?;
      let [start, stop]: [usize; 2] =
        serde_json::from_value(c.profile["slices"][slices.to_string()][index].clone())?;
      let head = c.profile["head"].as_str().ok_or("Missing head weight")?;
      self.ck.require(head, &[c.vocabulary, c.width])?;
      let matrix = self
        .ck
        .slice(head, start * c.width, (stop - start) * c.width)?;
      params.insert(
        "norm.weight".into(),
        self.ck.tensor("norm.weight", &[c.width])?,
      );
      info["start"] = json!(start);
      info["stop"] = json!(stop);
      Network::new(c, &params, 1).head(&matrix)?
    };
    fs::create_dir(self.output)?;
    self.write("", model, None)?;
    Ok(info)
  }

  fn layer(&mut self, index: usize, plan: Graph) -> Result<Value> {
    let (mode, rows, configured) = (plan.mode, plan.rows, plan.capacity);
    let family = self.c.family;
    let spec = family.layer(index)?;
    let graphs = plan.plan()?;
    let graph = graphs
      .get(index)
      .filter(|g| !g.is_null())
      .ok_or("Invalid dense graph layer")?;
    let capacity = graph["capacity"]
      .as_u64()
      .or_else(|| match mode {
        Mode::Step | Mode::Probe => configured.map(|n| n as u64),
        _ => None,
      })
      .ok_or("Missing dense graph capacity")? as usize;
    let mut info = json!({"model":self.c.config["model_type"],"layer":index,
      "capacity":capacity,"precision":self.precision});
    if matches!(mode, Mode::Step | Mode::Rows) {
      info["cores"] = json!(self.cores);
      info["fixture"] = json!(self.fixture);
      info["kind"] = json!(spec.kind);
    }
    if matches!(mode, Mode::Rows | Mode::Probe) {
      info["rows"] = json!(rows);
    }
    let w = parameters(&self.ck, &self.c, index)?;
    fs::create_dir(self.output)?;
    if spec.heads == 0 {
      let mut filter = BufWriter::new(File::create_new(self.output.join("delta.f32"))?);
      for key in FILTER {
        for item in &w[key] {
          filter.write_all(&item.to_le_bytes())?;
        }
      }
      filter.flush()?;
      for (dir, input) in [("projection", true), ("output", false)] {
        let model = Network::new(&self.c, &w, rows).delta(input)?;
        self.write(dir, model, None)?;
      }
      return Ok(info);
    }
    if family == Family::Moe {
      let h = self.c.width;
      let mut sample = Vec::with_capacity(4 * h);
      for token in [2, 106, 1000, 12000] {
        sample.extend(self.ck.row("embed_tokens.weight", token, h)?);
      }
      let size = if rows == 1 { 64 } else { 8 };
      info["expert_relative_l2"] = json!(experts::check(&w, h, self.c.eps, &sample, size)?);
      if mode == Mode::Step {
        info["moe"] = json!(true);
        info["num_experts"] = json!(64);
      } else if rows != 1 {
        info["expert_group_size"] = json!(size);
      }
    }
    let packed = graph["packed"] == true;
    let mut model = Network::new(&self.c, &w, rows).attention(index, capacity, packed)?;
    drop(w);
    if matches!(mode, Mode::Step | Mode::Rows) {
      info["cache_owner"] = graph["owner"].clone();
      info["cache_shape"] = graph["cache"].clone();
    }
    if matches!(mode, Mode::Rows | Mode::Probe) {
      info["inputs"] = json!(shapes(&model.graph.input));
    }
    if mode == Mode::Rows {
      info["packed"] = json!(packed);
      info["outputs"] = graph["outputs"].clone();
    }
    if mode == Mode::Pair {
      packed::dynamic(&mut model, &graph["shapes"])?;
      self.write("", model, Some(&graph["shapes"]))?;
    } else {
      self.write("attention", model, None)?;
    }
    Ok(info)
  }
}

pub(in crate::deploy::rk1828) fn run(worker: &mut Worker, request: &Request) -> Result<Value> {
  use Request::*;
  let (root, out, fixture, cores, precision) = match request {
    Dense {
      checkpoint,
      output,
      fixture,
      cores,
      precision,
      ..
    }
    | DenseIo {
      checkpoint,
      output,
      fixture,
      cores,
      precision,
      ..
    } => (
      checkpoint,
      output,
      fixture.as_deref(),
      *cores,
      precision.as_deref(),
    ),
    GemmaRows {
      checkpoint,
      output,
      precision,
      ..
    } => (checkpoint, output, None, 1, precision.as_deref()),
    RowProbe {
      checkpoint,
      output,
      precision,
      ..
    } => (checkpoint, output, None, 1, Some(precision.as_str())),
  };
  if fixture.is_some() && precision.is_some() {
    return Err("Offline fixtures must not be used for a deployable conversion".into());
  }
  let c = Architecture::read(root)?;
  let ck = Checkpoint::open(root, fixture)?;
  let window = c.config["sliding_window"].as_u64().map(|v| v as usize);
  let mut job = Export {
    worker,
    c,
    ck,
    output: out,
    fixture: fixture.is_some(),
    cores,
    precision,
  };
  let (index, mode, rows, capacity, packed, packed_producers) = match request {
    DenseIo {
      part,
      capacity,
      head_slices,
      rows,
      ..
    } => {
      return if part == "tables" {
        job.tables(*capacity)
      } else {
        job.io(part, *head_slices, *rows)
      };
    }
    Dense {
      layer, capacity, ..
    } => (*layer, Mode::Step, 1, Some(*capacity), false, false),
    RowProbe {
      layer,
      rows,
      capacity,
      ..
    } => (*layer, Mode::Probe, *rows, Some(*capacity), false, false),
    GemmaRows {
      layer,
      rows,
      capacity,
      packed,
      packed_producers,
      shape_pair,
      ..
    } => {
      let mode = if *shape_pair { Mode::Pair } else { Mode::Rows };
      (*layer, mode, *rows, *capacity, *packed, *packed_producers)
    }
  };
  job.layer(
    index,
    Graph {
      family: job.c.family,
      mode,
      fixture: job.fixture,
      rows,
      capacity,
      precision: precision.map(str::to_owned),
      window,
      packed,
      packed_producers,
    },
  )
}
