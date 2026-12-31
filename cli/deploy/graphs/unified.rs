//! Gemma4-12B wide layers, with either separate M1 graphs or shared M128/M1 shapes.
use super::*;
use specferry_inference::text::{
  rk1828::{TextModel, TextProfile, M1_HEADS, UNIFIED_SPLIT_HEADS},
  Family, GEMMA4_12B,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

const RESIDENT: (u64, u64) = (550, 4850);

#[derive(Args)]
pub struct PackUnifiedBank {
  #[command(flatten)]
  paths: Paths,
  /// Verified Gemma4-12B C512 M1 package at matching precision.
  #[arg(long)]
  base: PathBuf,
  /// Wide graph row count, 64 or 128.
  #[arg(long)]
  rows: u64,
  /// Distinct layer indices, default 0 through 47.
  #[arg(long,num_args=1..,value_delimiter=',')]
  layers: Vec<usize>,
  #[arg(long)]
  packed: bool,
  /// Omit M1 duplicates, allow a single prediction only.
  #[arg(long, conflicts_with = "resident")]
  prefill_only: bool,
  /// Use the supervised resident placement limits for packed M128 generation.
  #[arg(long, requires = "packed")]
  resident: bool,
  /// Directory of eight ordered vocabulary slices.
  #[arg(long, requires = "resident")]
  split_heads: Option<PathBuf>,
  /// Enable M128/M1 shape pairs with shared weights at this precision.
  #[arg(long, value_parser = ["w4a16","w6a16","w8a16"])]
  #[arg(requires = "resident", conflicts_with = "split_heads")]
  pair_precision: Option<String>,
  #[arg(long, default_value_t = 512)]
  capacity: u64,
  /// Rotary table directory for the target capacity.
  #[arg(long)]
  rotary: Option<PathBuf>,
}

fn check_layer(info: &Value, i: usize, rows: u64, packed: bool) -> Result<()> {
  let layer = Family::Unified.layer(i)?;
  let (heads, width, hidden) = (layer.heads, layer.width, GEMMA4_12B.hidden);
  let cache = json!([1, heads, 512 - rows, width]);
  let inputs = if packed {
    json!({"bundle":[1,rows,hidden+2*width+512],"history":[1,2*heads,512-rows,width]})
  } else {
    json!({"hidden":[1,rows,hidden],"cos":[1,rows,width],"sin":[1,rows,width],
      "key":cache,"value":cache,"mask":[1,1,rows,512]})
  };
  let ports = if packed { PACKED } else { ATTENTION };
  require(
    info,
    json!({"model":"gemma4_unified_text","layer":i,"kind":layer.kind,"cache_owner":layer.owner,
    "cache_shape":cache,"cores":1,"fixture":false,"precision":"w4a16","packed":packed,
    "capacity":512,"rows":rows,"inputs":inputs,"outputs":ports.1}),
    &format!("Gemma4-12B layer {i}"),
  )
}

fn shape_pair(index: usize, capacity: u64) -> Result<Layout> {
  let layer = Family::Unified.layer(index)?;
  let (heads, width) = (layer.heads as u64, layer.width as u64);
  let hidden = GEMMA4_12B.hidden as u64;
  Ok(Layout::Pair([128u64, 1].map(|rows| {
    [
      json!([1, rows, hidden + 2 * width + capacity]),
      json!([1, 1, capacity - rows, width, 16]),
      json!([1, rows, hidden + 2 * heads * width]),
    ]
  })))
}

impl PackUnifiedBank {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    let inputs = [
      Some(self.base.as_path()),
      self.split_heads.as_deref(),
      self.rotary.as_deref(),
    ];
    self.paths.package(&inputs, |stage| self.build(stage))
  }

  fn selected(&self, deployment: TextProfile) -> Result<BTreeSet<usize>> {
    let pair = self.pair_precision.is_some();
    if !deployment.supports_unified(self.rows.try_into()?, pair) {
      return Err("Unsupported Gemma4-12B width, precision or capacity".into());
    }
    if self.capacity > 512 && (!pair || self.rotary.is_none()) {
      return Err("Long contexts require shape pairs and matching rotary tables".into());
    }
    let layers: BTreeSet<_> = if self.layers.is_empty() {
      (0..GEMMA4_12B.layers).collect()
    } else {
      self.layers.iter().copied().collect()
    };
    if layers.iter().any(|&i| i >= GEMMA4_12B.layers)
      || (!self.layers.is_empty() && layers.len() != self.layers.len())
    {
      return Err("Expected distinct Gemma4-12B layer indices".into());
    }
    if self.resident {
      let n = if pair || self.split_heads.is_some() {
        12
      } else {
        11
      };
      if self.rows != 128
        || !self.packed
        || self.prefill_only
        || (0..4).any(|card| layers.iter().filter(|&&i| i / 12 == card).count() != n)
      {
        return Err(format!("Resident M128 requires {n} packed layers per card").into());
      }
    }
    Ok(layers)
  }

  fn build(&self, stage: &mut Stage) -> Result<()> {
    let precision = self.pair_precision.as_deref().unwrap_or("w4a16");
    let model = TextModel::Gemma4Unified;
    let deployment = TextProfile::new(model, self.capacity.try_into()?, precision)?;
    let selected = self.selected(deployment)?;
    let identity = TextProfile::new(model, 512, precision)?.header();
    let base = Base::open(&self.base, |header, fixed| {
      if !fixed && header == identity {
        Ok(DEFAULT_LIMITS)
      } else if !fixed
        && self.capacity > 512
        && header == format!("{identity} generate 128 packed pair4")
      {
        Ok(RESIDENT)
      } else {
        Err("Expected a verified Gemma4-12B C512 base at matching precision".into())
      }
    })?;
    let mut costs = Costs::default();
    if let Some(heads) = &self.split_heads {
      let hidden = GEMMA4_12B.hidden;
      let slice = model.head_width(hidden, UNIFIED_SPLIT_HEADS)? as usize;
      for i in 0..UNIFIED_SPLIT_HEADS {
        let name = format!("head{i}");
        let path = heads.join(&name);
        require(
          &metadata(&path.join("part.json"))?,
          json!({"model":"gemma4_unified_text","part":name,"hidden_size":hidden,
            "precision":"w4a16","cores":1,"fixture":false,"start":i*slice,"stop":(i+1)*slice}),
          &name,
        )?;
        costs.add(
          i / 2,
          &name,
          stage.compiled(&path, &name, HEAD, Layout::Static)?,
        );
      }
    } else {
      for card in 0..M1_HEADS {
        let name = format!("head{card}");
        costs.add(card, &name, base.graph(stage, card, &name)?);
      }
    }

    for i in 0..GEMMA4_12B.layers {
      let card = i / 12;
      let layer = format!("layer-{i:02}");
      let name = format!("{layer}/attention");
      let path = self.paths.converted.join(&layer);
      if self.pair_precision.is_some() {
        let expected = json!({"model":"gemma4_unified_text","layer":i,"precision":precision,
          "capacity":self.capacity});
        if metadata(&path.join("pair.json"))? != expected {
          return Err(format!("Wrong dual-shape layer at {}", path.display()).into());
        }
        let layout = shape_pair(i, self.capacity)?;
        costs.add(card, &name, stage.compiled(&path, &name, PACKED, layout)?);
        continue;
      }
      if !self.prefill_only || !selected.contains(&i) {
        costs.add(card, &name, base.graph(stage, card, &name)?);
      }
      if selected.contains(&i) {
        check_layer(
          &metadata(&path.join("layer.json"))?,
          i,
          self.rows,
          self.packed,
        )?;
        let wide = format!("wide/{name}");
        let ports = if self.packed { PACKED } else { ATTENTION };
        let cost = stage.compiled(&path.join("attention"), &wide, ports, Layout::Static)?;
        costs.add(card, &wide, cost);
      }
    }
    let limits = if self.resident {
      RESIDENT
    } else {
      DEFAULT_LIMITS
    };
    let (bindings, plan) = costs.place(None, limits, false)?;
    let mode = if self.prefill_only {
      "prefill"
    } else {
      "generate"
    };
    let packing = if self.packed { "packed" } else { "separate" };
    let profile = if self.pair_precision.is_some() {
      " pair4"
    } else if self.split_heads.is_some() {
      " resident8"
    } else if self.resident {
      " resident4"
    } else {
      ""
    };
    let mut text = format!(
      "{} {mode} {} {packing}{profile}\n",
      deployment.header(),
      self.rows
    );
    for (name, (card, core)) in bindings {
      let (_, cost) = plan.bytes_by_graph.0[card]
        .iter()
        .find(|(k, _)| k == &name)
        .ok_or("Missing graph cost")?;
      // The runner bounds each graph separately even in the resident profile.
      if *cost >= 512 * MIB {
        return Err(format!("Graph exceeds Gemma4-12B loader budget: {name}").into());
      }
      let weight = weight_size(&stage.root.join(&name))?;
      writeln!(text, "{name}\t{card}\t{core}\t{cost}\t{weight}")?;
    }
    stage.text("placement.tsv", text)?;
    base.link(
      stage,
      "tables/embed_tokens.bf16",
      u64::from(GEMMA4_12B.vocabulary) * GEMMA4_12B.hidden as u64 * 2,
    )?;
    if let Some(dir) = &self.rotary {
      stage.rotary(dir, self.capacity, false)?;
    } else {
      for (name, width) in [
        ("full_attention.f16", GEMMA4_FULL_WIDTH),
        ("sliding_attention.f16", GEMMA4_SLIDING_WIDTH),
      ] {
        base.link(
          stage,
          &format!("tables/{name}"),
          self.capacity * width as u64 * 4,
        )?;
      }
    }
    stage.plan(plan.bytes_by_core, plan)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn wide_ports_match_exported_unified_layers() {
    for (i, heads, width) in [(0, 8, 256), (5, 1, 512)] {
      let kind = if i == 0 {
        "sliding_attention"
      } else {
        "full_attention"
      };
      let mut info = json!({"model":"gemma4_unified_text","layer":i,"kind":kind,"cache_owner":i,
        "cache_shape":[1,heads,384,width],"cores":1,"fixture":false,"precision":"w4a16",
        "packed":true,"capacity":512,"rows":128,"inputs":{
          "bundle":[1,128,3840+2*width+512],"history":[1,2*heads,384,width]},"outputs":["result"]});
      check_layer(&info, i, 128, true).unwrap();
      info["cache_owner"] = json!(23);
      assert!(check_layer(&info, i, 128, true).is_err());
      info["cache_owner"] = json!(i);
      info["inputs"] = json!({});
      assert!(check_layer(&info, i, 128, true).is_err());
    }
  }

  #[test]
  fn shared_shape_plan_counts_one_peak_and_largest_buffer_per_port() {
    let mut ios = Vec::new();
    let mut graphs = Vec::new();
    for (id, rows) in [(0, 128), (1, 1)] {
      let port = |name: &str, shape: Value, n: u64| {
        json!({
        "name":name,"shape":shape,"type":"float16","plan_size":n})
      };
      let bundle = port(
        "bundle",
        json!([1, rows, 4864]),
        if id == 0 { 8192 } else { 4096 },
      );
      let hist = port(
        "history",
        json!([1, 1, 512 - rows, 256, 16]),
        if id == 1 { 8192 } else { 4096 },
      );
      let result = port("result", json!([1, rows, 7936]), 1024);
      ios.push(json!({"shape_id":id,"inputs":[bundle,hist],"outputs":[result]}));
      graphs.push(
        json!({"memory_allocations":[{"core_index":0,"weights_size":64,
        "total_size":1048576*(id+1)}]}),
      );
    }
    let mut report = json!({"header":{"io_configs":ios},"sub_models":[{"compute_graphs":graphs}]});
    let cost = |v: &Value| {
      graph_cost(
        &format!("const modelData = {v};\n"),
        64,
        PACKED.0,
        PACKED.1,
        shape_pair(0, 512).unwrap(),
      )
    };
    assert_eq!(
      cost(&report).unwrap(),
      2 * MIB + 2 * (8192 + 8192 + 4096) + 262144
    );
    report["header"]["io_configs"][1]["shape_id"] = json!(0);
    assert!(cost(&report).is_err());
    report["header"]["io_configs"][1]["shape_id"] = json!(1);
    report["header"]["io_configs"][1]["inputs"][1]["shape"][2] = json!(510);
    assert!(cost(&report).is_err());
  }
}
