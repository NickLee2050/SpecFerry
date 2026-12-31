use super::{
  checkpoint::{Architecture, Checkpoint},
  experts,
  network::{filtered_parameters, parameters, Network, Parameters, FILTER},
  Family, Graph, Mode,
};
use crate::deploy::{
  onnx,
  rk1828::{layers::Request, packed, Worker},
};
use onnx_protobuf::{ModelProto, ValueInfoProto};
use serde_json::{json, Value};
use specferry_inference::{
  tensor::{read_f32, write_words},
  Result,
};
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
    self.write_on(child, model, pair, self.cores)
  }

  fn write_on(
    &mut self,
    child: &str,
    model: ModelProto,
    pair: Option<&Value>,
    cores: usize,
  ) -> Result<()> {
    let directory = self.output.join(child);
    if !child.is_empty() {
      fs::create_dir(&directory)?;
    }
    let source = directory.join(if pair.is_some() && child.is_empty() {
      "model.onnx"
    } else {
      "step.onnx"
    });
    onnx::save(&model, &source)?;
    let Some(precision) = self.precision else {
      return Ok(());
    };
    let config = super::super::export::run(json!({"action":"config","cores":cores,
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

  fn check_experts(&self, w: &Parameters, size: usize) -> Result<f64> {
    let h = self.c.width;
    let mut sample = Vec::with_capacity(4 * h);
    for token in [2, 106, 1000, 12000] {
      sample.extend(self.ck.row("embed_tokens.weight", token, h)?);
    }
    experts::check(w, h, self.c.eps, &sample, size)
  }

  // Static probes contain both graphs. Each resident shape pair is a standalone
  // bank, so changing the attention profile never requires recompiling the FFN.
  fn routed(
    &mut self,
    index: usize,
    plan: Graph,
    ffn_pair: bool,
    channel_softmax: bool,
    hidden: Option<&Path>,
  ) -> Result<Value> {
    let rows = plan.rows;
    let attention_pair = plan.partner.is_some();
    let graphs = plan.plan()?;
    let graph = graphs.get(index).ok_or("Missing routed layer")?;
    let capacity = serde_json::from_value(graph["capacity"].clone())?;
    let mut info = json!({"model":self.c.config["model_type"],"layer":index,"rows":rows,
      "capacity":capacity,"precision":self.precision});
    let bundle = hidden
      .map(|path| -> Result<_> {
        if path.metadata()?.len() != (rows * self.c.width * 4) as u64 {
          return Err("Expected exactly one FP32 input block for the routed layer".into());
        }
        experts::probe_input(&self.c, index, rows, capacity, &read_f32(path)?)
      })
      .transpose()?;
    let weights = filtered_parameters(&self.ck, &self.c, index, |name| {
      let attention = name.starts_with("self_attn.")
        || name == "input_layernorm.weight"
        || name == "post_attention_layernorm.weight";
      name.starts_with("router.")
        || if attention {
          !ffn_pair
        } else {
          !attention_pair
        }
    })?;
    if !attention_pair {
      info["expert_relative_l2"] = json!(self.check_experts(&weights, 8)?);
    }
    fs::create_dir(self.output)?;
    for (name, cores, pair) in [
      ("attention", 1, attention_pair.then_some(&graph["shapes"])),
      ("ffn", 8, ffn_pair.then_some(&graph["ffn_shapes"])),
    ] {
      if pair.is_none() && (attention_pair || ffn_pair) {
        continue;
      }
      let net = Network::new(&self.c, &weights, rows);
      let mut model = if name == "attention" {
        info["channel_softmax"] = json!(channel_softmax);
        net.routed_attention(index, capacity, channel_softmax)?
      } else {
        net.routed_ffn()?
      };
      info[name] = json!({"cores":cores,"static_inputs":shapes(&model.graph.input),
        "static_outputs":shapes(&model.graph.output),"profiles":pair});
      if let Some(shapes) = pair {
        packed::history(&mut model, shapes)?;
      }
      self.write_on(if pair.is_some() { "" } else { name }, model, pair, cores)?;
    }
    if let Some(bundle) = bundle {
      write_words(&self.output.join("bundle.f16"), &bundle, u16::to_le_bytes)?;
      info["hidden"] = json!(hidden);
    }
    write_words(
      &self.output.join("scale.f32"),
      &weights["router.per_expert_scale"],
      f32::to_le_bytes,
    )?;
    writeln!(
      File::create_new(self.output.join("shape"))?,
      "{index} {rows}"
    )?;
    Ok(info)
  }

  fn layer(&mut self, index: usize, plan: Graph) -> Result<Value> {
    let (mode, rows, configured) = (plan.mode, plan.rows, plan.capacity);
    let family = self.c.family;
    let spec = family.layer(index)?;
    let grouping = plan.grouping.clone().unwrap_or_else(|| "separate".into());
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
      if mode == Mode::Probe {
        info["projection_grouping"] = json!(grouping);
      }
      let mut filter = BufWriter::new(File::create_new(self.output.join("delta.f32"))?);
      for key in FILTER {
        for item in &w[key] {
          filter.write_all(&item.to_le_bytes())?;
        }
      }
      filter.flush()?;
      for (dir, input) in [("projection", true), ("output", false)] {
        let model = Network::new(&self.c, &w, rows).delta(input, &grouping)?;
        self.write(dir, model, None)?;
      }
      return Ok(info);
    }
    if family == Family::Moe {
      let size = if rows == 1 { 64 } else { 8 };
      info["expert_relative_l2"] = json!(self.check_experts(&w, size)?);
      if mode == Mode::Step {
        info["moe"] = json!(true);
        info["num_experts"] = json!(64);
      } else if rows != 1 {
        info["expert_group_size"] = json!(size);
      }
    }
    let packed = graph["packed"] == true;
    let mut net = Network::new(&self.c, &w, rows);
    net.repeat = graph["repeat"] == true;
    net.separate = graph["separate"] == true;
    net.dynamic_capacity = graph.get("history_capacities").is_some();
    if mode == Mode::Probe && net.repeat {
      info["repeat_current_kv"] = json!(true);
    }
    if mode == Mode::Rows && (net.repeat || net.separate) {
      info["attention_layout"] = json!("repeat-current-kv-v1");
    }
    let mut model = net.attention(index, capacity, packed)?;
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
    if let Some(capacities) = graph.get("history_capacities") {
      info["history_capacities"] = capacities.clone();
      if let Some(queries) = graph.get("query_rows") {
        info["query_rows"] = queries.clone();
      }
      packed::history(&mut model, &graph["shapes"])?;
      self.write("attention", model, Some(&graph["shapes"]))?;
    } else if mode == Mode::Pair {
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
    GemmaSession { .. } => return Err("Session export uses the model library".into()),
    GemmaRouted {
      checkpoint, output, ..
    } => (checkpoint, output, None, 1, Some("w6a16")),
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
    GemmaSession { .. } => return Err("Expected a layer request".into()),
    GemmaRouted { layer, rows, .. } => (*layer, Mode::Routed, *rows, Some(512), true, false),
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
  let mut plan = Graph {
    family: job.c.family,
    mode,
    fixture: job.fixture,
    rows,
    capacity,
    precision: precision.map(str::to_owned),
    window,
    packed,
    packed_producers,
    grouping: None,
    partner: None,
    repeat_current_kv: false,
    match_attention: false,
    joint_shapes: false,
    history_shapes: false,
  };
  match request {
    GemmaRouted {
      hidden,
      partner,
      ffn_pair,
      channel_softmax,
      ..
    } => {
      plan.partner = *partner;
      return job.routed(index, plan, *ffn_pair, *channel_softmax, hidden.as_deref());
    }
    RowProbe {
      projection_grouping,
      repeat_current_kv,
      ..
    } => {
      plan.grouping = Some(projection_grouping.clone());
      plan.repeat_current_kv = *repeat_current_kv;
    }
    GemmaRows {
      history_shapes,
      joint_shapes,
      match_attention,
      ..
    } => {
      plan.history_shapes = *history_shapes;
      plan.joint_shapes = *joint_shapes;
      plan.match_attention = *match_attention;
    }
    _ => {}
  }
  job.layer(index, plan)
}
