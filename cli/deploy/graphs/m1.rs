use super::*;
use clap::builder::{PossibleValuesParser, TypedValueParser};
use specferry_inference::text::{
  qwen_delta_layer,
  rk1828::{Precision, TextModel, TextProfile, M1_HEADS},
  Qwen35 as QwenGeometry, E4B_PLE_WIDTH,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

fn model_names() -> impl TypedValueParser<Value = TextModel> {
  let label = |model: TextModel| match model {
    TextModel::Qwen35 => "qwen3.5-9b",
    TextModel::Qwen35Small => "qwen3.5-0.8b",
    _ => model.name(),
  };
  PossibleValuesParser::new(TextModel::ALL.map(label)).map(move |name| {
    TextModel::ALL
      .into_iter()
      .find(|&model| label(model) == name)
      .expect("validated model")
  })
}

fn limits(profile: TextProfile, fixed: bool) -> Result<(u64, u64)> {
  use Precision::{W4A16, W6A16, W8A16};
  use TextModel::Gemma4Moe;
  let TextProfile {
    model,
    precision,
    capacity,
  } = profile;
  if fixed {
    if model != Gemma4Moe || !matches!((precision, capacity), (W6A16, 2048) | (W8A16, 1024)) {
      return Err("Fixed KV requires Gemma4-14B-A4B W6 C2048 or W8 C1024".into());
    }
    return Ok((592, 5000));
  }
  Ok(match (model, precision, capacity) {
    (m, _, _) if m.family().qwen() => DEFAULT_LIMITS,
    (_, W8A16, _) | (Gemma4Moe, W4A16, 2048) => EXTENDED_LIMITS,
    (Gemma4Moe, W6A16, 1024) => (512, 4800),
    _ => DEFAULT_LIMITS,
  })
}

#[derive(Args)]
pub struct PackGraphs {
  #[command(flatten)]
  paths: Paths,
  /// SpecFerry M1 model matching the converted layers and vocabulary.
  #[arg(long, value_parser = model_names())]
  name: TextModel,
  #[arg(long, default_value_t = 128)]
  capacity: u64,
  #[arg(long, value_parser=["w4a16","w6a16","w8a16"],default_value="w4a16")]
  precision: String,
  /// Smaller verified M1 package at the same precision.
  #[arg(long)]
  base: Option<PathBuf>,
  /// Count one fixed KV binding for A4B M1 W6 C2048 or W8 C1024. Live checks still apply.
  #[arg(long)]
  fixed_kv_budget: bool,
}

impl PackGraphs {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    self
      .paths
      .package(&[self.base.as_deref()], |stage| self.build(stage))
  }

  fn profile(&self) -> Result<TextProfile> {
    TextProfile::new(self.name, self.capacity.try_into()?, &self.precision)
  }

  fn base(&self) -> Result<Option<Base<'_>>> {
    let Some(root) = self.base.as_deref() else {
      return Ok(None);
    };
    let requested = self.profile()?;
    let base = Base::open(root, |header, fixed| {
      let mismatch = "Expected a smaller M1 deployment at matching precision";
      let base = TextProfile::parse_m1(header).map_err(|_| mismatch)?;
      if base.model != requested.model
        || base.precision != requested.precision
        || base.capacity >= requested.capacity
      {
        return Err(mismatch.into());
      }
      limits(base, fixed)
    })?;
    let layers = self.name.family().dimensions().layers;
    let count = layers
      + M1_HEADS
      + match self.name {
        m if m.family().qwen() => (0..layers).filter(|&i| qwen_delta_layer(i)).count(),
        TextModel::Gemma4 => 1,
        _ => 0,
      };
    if base.placements.len() != count {
      return Err("Unexpected base graph count".into());
    }
    Ok(Some(base))
  }

  fn info(&self, path: &str) -> Result<Value> {
    let info = metadata(&self.paths.converted.join(path))?;
    let model = match self.name {
      m if m.family().qwen() => "qwen3_5_text",
      TextModel::Gemma4Unified => "gemma4_unified_text",
      _ => "gemma4_text",
    };
    require(
      &info,
      json!({"model":model,"precision":self.precision,"cores":1}),
      path,
    )?;
    if info["fixture"] != false {
      return Err(format!("Expected a full checkpoint in {path}").into());
    }
    Ok(info)
  }

  fn layer(&self, i: usize, layouts: &mut BTreeSet<Option<String>>) -> Result<(Ports, Layout)> {
    let path = format!("layer-{i:02}/layer.json");
    let info = self.info(&path)?;
    require(&info, json!({"layer":i,"capacity":self.capacity}), &path)?;
    let model = self.name;
    let layer = model.family().layer(i)?;
    if layer.heads == 0 {
      if info
        .get("kind")
        .is_some_and(|kind| kind != "linear_attention")
      {
        return Err(format!("Expected Qwen linear attention in {path}").into());
      }
      return Ok(((&["hidden"], &["projection"]), Layout::Static));
    }
    let owner = layer.owner;
    let (heads, width) = (layer.heads as u64, layer.width as u64);
    let slots = self.capacity - u64::from(owner == i);
    require(
      &info,
      json!({"cache_owner":owner,"cache_shape":[1,heads,slots,width]}),
      &path,
    )?;
    if !model.family().qwen() || info.get("kind").is_some() {
      require(&info, json!({"kind":layer.kind}), &path)?;
    }
    let moe = model == TextModel::Gemma4Moe;
    if info.get("moe").unwrap_or(&Value::Bool(false)) != moe || (moe && info["num_experts"] != 64) {
      return Err(format!("Wrong expert configuration in {path}").into());
    }
    let packed = self.profile()?.requires_packed_bank();
    if packed {
      require(&info, json!({"rows":1,"packed":true}), &path)?;
      layouts.insert(attention_layout(&info)?);
    } else if info.get("packed").is_some_and(|v| v != false)
      || info.get("rows").is_some_and(|v| v != 1)
      || attention_layout(&info)?.is_some()
    {
      return Err(format!("Expected separate M1 ports in {path}").into());
    }
    let ports = if model == TextModel::Gemma4 {
      e4b_ports(packed, owner != i)
    } else {
      ATTENTION
    };
    let layout = if self.fixed_kv_budget {
      Layout::FixedKv([heads, slots, width])
    } else {
      Layout::Static
    };
    Ok((ports, layout))
  }

  fn build(&self, stage: &mut Stage) -> Result<()> {
    let model = self.name;
    let profile = self.profile()?;
    let dims = model.family().dimensions();
    let (layers, width) = (dims.layers, dims.hidden);
    let slice = model.head_width(width, M1_HEADS)? as usize;
    let limits = limits(profile, self.fixed_kv_budget)?;
    let base = self.base()?;
    let src = &self.paths.converted;
    let mut costs = Costs::default();
    let mut layouts = BTreeSet::new();
    for i in 0..layers {
      let card = i * 4 / layers;
      let name = format!("layer-{i:02}");
      let delta = model.family().qwen() && qwen_delta_layer(i);
      if delta {
        let bytes = QwenGeometry::from_hidden(width)?.delta_table_bytes();
        let projection = format!("{name}/projection");
        let output = format!("{name}/output");
        let table = format!("{name}/delta.f32");
        if let Some(base) = &base {
          for part in [&projection, &output] {
            costs.add(card, part, base.graph(stage, card, part)?);
          }
          base.link(stage, &table, bytes)?;
        } else {
          let (ports, layout) = self.layer(i, &mut layouts)?;
          costs.add(
            card,
            &projection,
            stage.compiled(&src.join(&projection), &projection, ports, layout)?,
          );
          let ports: Ports = (&["hidden", "mixed"], &["result"]);
          costs.add(
            card,
            &output,
            stage.compiled(&src.join(&output), &output, ports, Layout::Static)?,
          );
          stage.link(&src.join(&table), &table, bytes)?;
        }
      } else {
        let (ports, layout) = self.layer(i, &mut layouts)?;
        let graph = format!("{name}/attention");
        costs.add(
          card,
          &graph,
          stage.compiled(&src.join(&graph), &graph, ports, layout)?,
        );
      }
    }
    stage.attention_layout(&layouts, self.capacity, &self.precision)?;
    // A4B has a spare core on each seven-layer card. Place two W6/W8 heads there.
    for i in 0..M1_HEADS {
      let name = format!("head{i}");
      let card = if model == TextModel::Gemma4Moe && self.precision != "w4a16" {
        1 + 2 * (i / 2)
      } else {
        i
      };
      let bytes = if let Some(base) = &base {
        base.graph(stage, card, &name)?
      } else {
        let info = self.info(&format!("{name}/part.json"))?;
        require(&info, json!({"start":slice*i,"stop":slice*(i+1)}), &name)?;
        if info.get("part").is_some_and(|part| part != &name)
          || info.get("hidden_size").is_some_and(|n| n != width)
          || (matches!(model, TextModel::Gemma4Unified | TextModel::Gemma4Moe)
            && info["hidden_size"] != width)
          || (model == TextModel::Gemma4Moe && info["num_experts"] != 64)
          || (model == TextModel::Gemma4Unified && !info["num_experts"].is_null())
        {
          return Err(format!("Wrong vocabulary slice or variant in {name}").into());
        }
        stage.compiled(&src.join(&name), &name, HEAD, Layout::Static)?
      };
      costs.add(card, &name, bytes);
    }
    if model == TextModel::Gemma4 {
      let cost = if let Some(base) = &base {
        base.graph(stage, 0, "ple")?
      } else {
        let info = self.info("ple/part.json")?;
        if info["part"] != "ple" || info.get("rows").is_some_and(|v| v != 1) {
          return Err("Missing per-layer input projection".into());
        }
        stage.compiled(&src.join("ple"), "ple", PLE, Layout::Static)?
      };
      costs.add(0, "ple", cost);
    }
    let embedding_bytes = u64::from(dims.vocabulary) * 2;
    let mut tables = vec![("embed_tokens.bf16", embedding_bytes * width as u64)];
    if model == TextModel::Gemma4 {
      tables.push((
        "embed_tokens_per_layer.bf16",
        embedding_bytes * (layers * E4B_PLE_WIDTH) as u64,
      ));
    }
    for (file, n) in tables {
      let path = format!("tables/{file}");
      if let Some(base) = &base {
        base.link(stage, &path, n)?;
      } else {
        stage.link(&src.join(&path), &path, n)?;
      }
    }
    stage.rotary(&src.join("tables"), self.capacity, model.family().qwen())?;
    // Widening Qwen replaces only attention graphs, without moving any graph.
    let pins = base
      .as_ref()
      .filter(|_| model.family().qwen())
      .map(|s| &s.placements);
    let (bindings, plan) = costs.place(pins, limits, self.fixed_kv_budget)?;
    let mut text = profile.m1_header();
    text.push('\n');
    for (name, (card, core)) in bindings {
      writeln!(text, "{name}\t{card}\t{core}")?;
    }
    stage.text("placement.tsv", text)?;
    stage.plan(plan.bytes_by_core, plan)
  }
}

#[cfg(test)]
mod tests {
  use super::super::tests::{graph, sparse, stage, write, Scratch};
  use super::*;
  use std::os::unix::fs::MetadataExt;

  fn args(root: &Path, model: TextModel, capacity: u64, prec: &str) -> PackGraphs {
    PackGraphs {
      paths: Paths {
        converted: root.join(format!("src{capacity}")),
        output: root.join(format!("pkg{capacity}")),
      },
      name: model,
      capacity,
      precision: prec.into(),
      base: None,
      fixed_kv_budget: false,
    }
  }

  fn attention(i: usize, cap: u64, precision: &str) -> Value {
    json!({"model":"qwen3_5_text","precision":precision,"cores":1,"fixture":false,
       "layer":i,"capacity":cap,"cache_owner":i,"cache_shape":[1,4,cap-1,256]})
  }

  #[test]
  fn capacity_precision_model_and_kv_must_match() {
    let temp = Scratch::new("layers");
    for precision in ["w6a16", "w8a16"] {
      let mut a = args(&temp.0, TextModel::Qwen35, 512, precision);
      let path = a.paths.converted.join("layer-03/layer.json");
      let validate = |request: &PackGraphs| request.layer(3, &mut BTreeSet::new()).is_ok();
      let mut meta = attention(3, 512, precision);
      write(&path, meta.to_string());
      assert!(validate(&a));
      a.precision = "w4a16".into();
      assert!(!validate(&a));
      a.precision = precision.into();
      a.capacity = 128;
      assert!(!validate(&a));
      a.capacity = 512;
      meta["cache_shape"][2] = json!(127);
      write(&path, meta.to_string());
      assert!(!validate(&a));
      meta["cache_shape"][2] = json!(511);
      meta["model"] = json!("qwen3_5_moe_text");
      write(&path, meta.to_string());
      assert!(!validate(&a));
    }
    assert!(TextProfile::new(TextModel::Qwen35, 256, "w4a16").is_err());
    assert!(TextProfile::new(TextModel::Gemma4Unified, 128, "w6a16").is_err());
    let fixed = |model, precision| limits(TextProfile::new(model, 2048, precision).unwrap(), true);
    assert!(fixed(TextModel::Gemma4, "w6a16").is_err());
    assert!(fixed(TextModel::Gemma4Moe, "w8a16").is_err());
    assert_eq!(fixed(TextModel::Gemma4Moe, "w6a16").unwrap(), (592, 5000));
    // Same capacity and card count cannot substitute for the wrong model or precision.
    for model in [TextModel::Gemma4Moe, TextModel::Gemma4Unified] {
      let a = args(&temp.0, model, 512, "w8a16");
      let info = json!({"model":"gemma4_text","precision":"w4a16","cores":1,"fixture":false});
      write(
        &a.paths.converted.join("layer-00/layer.json"),
        info.to_string(),
      );
      assert!(a.info("layer-00/layer.json").is_err());
    }
  }

  fn qwen_fixture(request: &PackGraphs) {
    let src = &request.paths.converted;
    let small = request.name == TextModel::Qwen35Small;
    let (layers, hidden, heads, table) = if small {
      (24, 1024, 2, 98_944)
    } else {
      (32, 4096, 4, 131_840)
    };
    for i in 0..layers {
      let path = src.join(format!("layer-{i:02}"));
      if i % 4 == 3 {
        graph(
          &path.join("attention"),
          ATTENTION,
          request.capacity * MIB / 128,
        );
      } else if request.base.is_none() {
        graph(
          &path.join("projection"),
          (&["hidden"], &["projection"]),
          MIB,
        );
        graph(
          &path.join("output"),
          (&["hidden", "mixed"], &["result"]),
          MIB,
        );
        sparse(&path.join("delta.f32"), table);
      } else {
        continue;
      }
      let mut meta = attention(i, request.capacity, "w4a16");
      meta["cache_shape"][1] = json!(heads);
      write(&path.join("layer.json"), meta.to_string());
    }
    if request.base.is_none() {
      for i in 0..4 {
        let path = src.join(format!("head{i}"));
        graph(&path, HEAD, MIB);
        let info = json!({"start":62080*i,"stop":62080*(i+1),"precision":"w4a16",
            "cores":1,"fixture":false,"model":"qwen3_5_text"});
        write(&path.join("part.json"), info.to_string());
      }
      sparse(&src.join("tables/embed_tokens.bf16"), 248320 * hidden * 2);
    }
    sparse(
      &src.join("tables/full_attention.f16"),
      request.capacity * 64 * 4,
    );
  }

  #[test]
  fn qwen_small_has_its_own_projection_table_and_head_shape() {
    let temp = Scratch::new("small-m1");
    let request = args(&temp.0, TextModel::Qwen35Small, 128, "w4a16");
    qwen_fixture(&request);
    request.build(&mut stage(&request.paths.output)).unwrap();
    let text = read(&request.paths.output.join("placement.tsv")).unwrap();
    assert_eq!(
      text.lines().next(),
      Some("specferry-qwen35-0.8b-c128-w4a16-v1")
    );
    assert_eq!(text.lines().count(), 1 + 24 + 18 + 4);
  }

  #[test]
  fn widening_qwen_changes_only_attention_and_rotary_and_keeps_original_cores() {
    let temp = Scratch::new("upgrade");
    let small = args(&temp.0, TextModel::Qwen35, 128, "w4a16");
    qwen_fixture(&small);
    let base = &small.paths.output;
    small.build(&mut stage(base)).unwrap();
    manifest::write(base).unwrap();
    let mut wide = args(&temp.0, TextModel::Qwen35, 512, "w4a16");
    wide.base = Some(base.clone());
    qwen_fixture(&wide);
    let output = &wide.paths.output;
    let mut target = stage(output);
    wide.build(&mut target).unwrap();
    let previous = read(&base.join("placement.tsv")).unwrap();
    assert_eq!(
      read(&output.join("placement.tsv")).unwrap(),
      previous.replace("c128", "c512")
    );
    for name in [
      "head0/model.weight",
      "layer-00/delta.f32",
      "tables/embed_tokens.bf16",
    ] {
      assert_eq!(
        base.join(name).metadata().unwrap().ino(),
        output.join(name).metadata().unwrap().ino()
      );
      assert!(target.inherited.contains_key(name));
    }
    assert_eq!(
      file_size(&output.join("tables/full_attention.f16")).unwrap(),
      512 * 64 * 4
    );
    assert!(!target.inherited.contains_key("tables/full_attention.f16"));
    let plan = metadata(&output.join("plan.json")).unwrap();
    let costs = &plan["bytes_by_graph"][0];
    assert_eq!(costs["layer-03/attention"], 4 * MIB + 18 * 4096 + 262144);
    assert_eq!(costs["layer-00/output"], MIB + 6 * 4096 + 262144);
    for precision in ["w6a16", "w8a16"] {
      wide.precision = precision.into();
      assert!(wide
        .base()
        .err()
        .unwrap()
        .to_string()
        .contains("matching precision"));
    }
    wide.precision = "w4a16".into();
    write(
      &base.join("placement.tsv"),
      previous.replace("c128", "c256"),
    );
    assert!(wide
      .base()
      .err()
      .unwrap()
      .to_string()
      .contains("matching precision"));
    // A same-length edit above reaches the semantic check. Truncation must fail earlier.
    write(&base.join("placement.tsv"), "truncated");
    let error = wide.base().err().unwrap().to_string();
    assert!(error.contains("Invalid package entry") && error.ends_with("placement.tsv"));
  }
}
