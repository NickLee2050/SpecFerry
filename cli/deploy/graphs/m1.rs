use super::*;
use clap::ValueEnum;
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Model {
  #[value(name = "qwen3.5-9b")]
  Qwen,
  #[value(name = "gemma4-e4b")]
  E4b,
  #[value(name = "gemma4-12b")]
  Unified,
  #[value(name = "gemma4-14b-a4b")]
  Moe,
}

impl Model {
  fn dimensions(self) -> (usize, u64, u64) {
    match self {
      Self::Qwen => (32, 4096, 62080),
      Self::E4b => (42, 2560, 65536),
      Self::Unified => (48, 3840, 65536),
      Self::Moe => (30, 2816, 65536),
    }
  }

  fn header(self, capacity: u64, precision: &str) -> String {
    let label = match self {
      Self::Qwen => "qwen35-9b",
      Self::E4b => "gemma4-e4b",
      Self::Unified => "gemma4-12b",
      Self::Moe => "gemma4-14b-a4b",
    };
    let packed = if self == Self::E4b && capacity >= 512 {
      " packed-m1"
    } else {
      ""
    };
    format!("specferry-{label}-c{capacity}-{precision}-v1{packed}")
  }

  fn limits(self, capacity: u64, precision: &str, fixed: bool) -> Result<(u64, u64)> {
    if !matches!(capacity, 128 | 512 | 1024 | 2048) {
      return Err("Unsupported text capacity".into());
    }
    if precision != "w4a16" && !(matches!(precision, "w6a16" | "w8a16") && capacity >= 512) {
      return Err("Higher precision requires C512 or larger".into());
    }
    if fixed {
      if self != Self::Moe || !matches!((precision, capacity), ("w6a16", 2048) | ("w8a16", 1024)) {
        return Err("Fixed KV requires Gemma4-14B-A4B W6 C2048 or W8 C1024".into());
      }
      return Ok((592, 5000));
    }
    Ok(match (self, precision, capacity) {
      (Self::Qwen, _, _) => DEFAULT_LIMITS,
      (_, "w8a16", _) | (Self::Moe, "w4a16", 2048) => EXTENDED_LIMITS,
      (Self::Moe, "w6a16", 1024) => (512, 4800),
      _ => DEFAULT_LIMITS,
    })
  }
}

#[derive(Args)]
pub struct PackGraphs {
  #[command(flatten)]
  paths: Paths,
  /// SpecFerry M1 model matching the converted layers and vocabulary.
  #[arg(long, value_enum)]
  name: Model,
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

  fn base(&self) -> Result<Option<Base<'_>>> {
    let Some(root) = self.base.as_deref() else {
      return Ok(None);
    };
    let base = Base::open(root, |header, fixed| {
      for cap in [128, 512, 1024] {
        if cap < self.capacity
          && (cap >= 512 || self.precision == "w4a16")
          && header == self.name.header(cap, &self.precision)
        {
          return self.name.limits(cap, &self.precision, fixed);
        }
      }
      Err("Expected a smaller M1 deployment at matching precision".into())
    })?;
    let count = match self.name {
      Model::Qwen => 60,
      Model::E4b => 47,
      _ => self.name.dimensions().0 + 4,
    };
    if base.placements.len() != count {
      return Err("Unexpected base graph count".into());
    }
    Ok(Some(base))
  }

  fn info(&self, path: &str) -> Result<Value> {
    let info = metadata(&self.paths.converted.join(path))?;
    let model = match self.name {
      Model::Qwen => "qwen3_5_text",
      Model::Unified => "gemma4_unified_text",
      _ => "gemma4_text",
    };
    require(
      &info,
      json!({"model":model,"precision":self.precision,"cores":1}),
      path,
    )?;
    let legacy_head = self.name == Model::Qwen && path.starts_with("head");
    if info["fixture"] != false && !(legacy_head && info.get("fixture").is_none()) {
      return Err(format!("Expected a full checkpoint in {path}").into());
    }
    Ok(info)
  }

  fn layer(&self, i: usize, layouts: &mut BTreeSet<Option<String>>) -> Result<(Ports, Layout)> {
    let path = format!("layer-{i:02}/layer.json");
    let info = self.info(&path)?;
    require(&info, json!({"layer":i,"capacity":self.capacity}), &path)?;
    let model = self.name;
    if model == Model::Qwen && i % 4 != 3 {
      if info
        .get("kind")
        .is_some_and(|kind| kind != "linear_attention")
      {
        return Err(format!("Expected Qwen linear attention in {path}").into());
      }
      return Ok(((&["hidden"], &["projection"]), Layout::Static));
    }
    let local = model != Model::Qwen && i % 6 != 5;
    let owner = if model == Model::E4b {
      i.min(if local { 22 } else { 23 })
    } else {
      i
    };
    let (heads, width) = match (model, local) {
      (Model::Qwen, _) => (4, 256),
      (Model::E4b, true) => (2, 256),
      (_, true) => (8, 256),
      (Model::Unified, false) => (1, 512),
      (_, false) => (2, 512),
    };
    let slots = self.capacity - u64::from(owner == i);
    require(
      &info,
      json!({"cache_owner":owner,"cache_shape":[1,heads,slots,width]}),
      &path,
    )?;
    let kind = if local {
      "sliding_attention"
    } else {
      "full_attention"
    };
    if model != Model::Qwen || info.get("kind").is_some() {
      require(&info, json!({"kind":kind}), &path)?;
    }
    let moe = model == Model::Moe;
    if info.get("moe").unwrap_or(&Value::Bool(false)) != moe || (moe && info["num_experts"] != 64) {
      return Err(format!("Wrong expert configuration in {path}").into());
    }
    let packed = model == Model::E4b && self.capacity >= 512;
    if packed {
      require(&info, json!({"rows":1,"packed":true}), &path)?;
      layouts.insert(attention_layout(&info)?);
    } else if info.get("packed").is_some_and(|v| v != false)
      || info.get("rows").is_some_and(|v| v != 1)
      || attention_layout(&info)?.is_some()
    {
      return Err(format!("Expected separate M1 ports in {path}").into());
    }
    let ports = if model == Model::E4b {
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
    let (layers, width, slice) = model.dimensions();
    let limits = model.limits(self.capacity, &self.precision, self.fixed_kv_budget)?;
    let base = self.base()?;
    let src = &self.paths.converted;
    let mut costs = Costs::default();
    let mut layouts = BTreeSet::new();
    for i in 0..layers {
      let card = i * 4 / layers;
      let name = format!("layer-{i:02}");
      let delta = model == Model::Qwen && i % 4 != 3;
      if delta {
        let projection = format!("{name}/projection");
        let output = format!("{name}/output");
        let table = format!("{name}/delta.f32");
        if let Some(base) = &base {
          for part in [&projection, &output] {
            costs.add(card, part, base.graph(stage, card, part)?);
          }
          base.link(stage, &table, 131840)?;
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
          stage.link(&src.join(&table), &table, 131840)?;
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
    for i in 0..4 {
      let name = format!("head{i}");
      let card = if model == Model::Moe && self.precision != "w4a16" {
        1 + 2 * (i / 2)
      } else {
        i
      };
      let bytes = if let Some(base) = &base {
        base.graph(stage, card, &name)?
      } else {
        let info = self.info(&format!("{name}/part.json"))?;
        require(
          &info,
          json!({"start":slice*i as u64,"stop":slice*(i+1) as u64}),
          &name,
        )?;
        if info.get("part").is_some_and(|part| part != &name)
          || info.get("hidden_size").is_some_and(|n| n != width)
          || (matches!(model, Model::Unified | Model::Moe) && info["hidden_size"] != width)
          || (model == Model::Moe && info["num_experts"] != 64)
          || (model == Model::Unified && !info["num_experts"].is_null())
        {
          return Err(format!("Wrong vocabulary slice or variant in {name}").into());
        }
        stage.compiled(&src.join(&name), &name, HEAD, Layout::Static)?
      };
      costs.add(card, &name, bytes);
    }
    if model == Model::E4b {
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
    let mut tables = vec![("embed_tokens.bf16", 4 * slice * width * 2)];
    if model == Model::E4b {
      tables.push(("embed_tokens_per_layer.bf16", 262144 * 42 * 256 * 2));
    }
    for (file, n) in tables {
      let path = format!("tables/{file}");
      if let Some(base) = &base {
        base.link(stage, &path, n)?;
      } else {
        stage.link(&src.join(&path), &path, n)?;
      }
    }
    stage.rotary(&src.join("tables"), self.capacity, model == Model::Qwen)?;
    // Widening Qwen replaces only eight attention graphs, without moving any graph.
    let pins = base
      .as_ref()
      .filter(|_| model == Model::Qwen)
      .map(|s| &s.placements);
    let (bindings, plan) = costs.place(pins, limits, self.fixed_kv_budget)?;
    let mut text = model.header(self.capacity, &self.precision);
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
  use crate::common::sha256_file;
  use std::os::unix::fs::MetadataExt;

  fn args(root: &Path, model: Model, capacity: u64, prec: &str) -> PackGraphs {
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
      let mut a = args(&temp.0, Model::Qwen, 512, precision);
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
    assert!(Model::Qwen.limits(256, "w4a16", false).is_err());
    assert!(Model::Unified.limits(128, "w6a16", false).is_err());
    assert!(Model::E4b.limits(2048, "w6a16", true).is_err());
    assert!(Model::Moe.limits(2048, "w8a16", true).is_err());
    assert_eq!(Model::Moe.limits(2048, "w6a16", true).unwrap(), (592, 5000));
    // Same capacity and card count cannot substitute for the wrong model or precision.
    for model in [Model::Moe, Model::Unified] {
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
    for i in 0..32 {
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
        sparse(&path.join("delta.f32"), 131840);
      } else {
        continue;
      }
      write(
        &path.join("layer.json"),
        attention(i, request.capacity, "w4a16").to_string(),
      );
    }
    if request.base.is_none() {
      for i in 0..4 {
        let path = src.join(format!("head{i}"));
        graph(&path, HEAD, MIB);
        let info = json!({"start":62080*i,"stop":62080*(i+1),"precision":"w4a16",
            "cores":1,"model":"qwen3_5_text"});
        write(&path.join("part.json"), info.to_string());
      }
      sparse(&src.join("tables/embed_tokens.bf16"), 248320 * 4096 * 2);
    }
    sparse(
      &src.join("tables/full_attention.f16"),
      request.capacity * 64 * 4,
    );
  }

  #[test]
  fn widening_qwen_changes_only_attention_and_rotary_and_keeps_original_cores() {
    let temp = Scratch::new("upgrade");
    let small = args(&temp.0, Model::Qwen, 128, "w4a16");
    qwen_fixture(&small);
    let base = &small.paths.output;
    small.build(&mut stage(base)).unwrap();
    // The embedding is a sparse zero table. Use its independently measured SHA-256
    // so regular unit tests need not read two GiB from the test filesystem.
    let mut sums = String::new();
    for name in manifest::files(base).unwrap() {
      let sha = if name == "tables/embed_tokens.bf16" {
        "235ea135c4122a71ed951a184e68c6f9a6aff72473a744f9844c8783ad8ec377".into()
      } else {
        sha256_file(&base.join(&name)).unwrap()
      };
      writeln!(sums, "{sha}  {name}").unwrap();
    }
    write(&base.join("SHA256SUMS"), sums);
    let mut wide = args(&temp.0, Model::Qwen, 512, "w4a16");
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
      .contains("Unverified"));
  }
}
