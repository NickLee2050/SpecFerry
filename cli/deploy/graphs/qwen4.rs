//! Qwen4-9B-A3B C128 deployment and compact attention/rotary upgrades.
use super::*;
use specferry_inference::text::qwen_delta_layer;
mod inputs;
pub(in crate::deploy) use inputs::{copy_table, shard_header, Qwen4Inputs};
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[path = "../../../framework/devices/rk1828/runtime/card_order.rs"]
mod card_order;

use crate::deploy::rk1828::QWEN4_REVISION as REVISION;
const INPUTS: [&str; 7] = [
  "token-embedding.bf16",
  "ngram-embedding.bf16",
  "ngram-multipliers.txt",
  "ngram-sizes.txt",
  "ngram-offsets.txt",
  "rotary-cos.f16",
  "rotary-sin.f16",
];

#[derive(Args)]
pub struct PackQwen4 {
  #[command(flatten)]
  paths: Paths,
  /// Decoder precision. The output head remains W6A16.
  #[arg(long,value_parser=["w4a16","w6a16","w8a16"],ignore_case=true)]
  precision: String,
  /// Four distinct PCIe device IDs in execution order.
  #[arg(long, num_args = 4)]
  devices: Vec<String>,
}

#[derive(Args)]
pub struct PatchQwen4 {
  #[command(flatten)]
  paths: Paths,
  /// Verified Qwen4 C128 package, not modified.
  #[arg(long)]
  base: PathBuf,
  /// Replacement rotary files and matching input asset metadata.
  #[arg(long)]
  inputs: PathBuf,
  #[arg(long, default_value_t = 512)]
  capacity: u64,
}

#[derive(Serialize, Deserialize)]
struct PackageInfo {
  checkpoint_revision: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  rknn3_toolkit_version: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  rknn3_runtime_version_tested_in_controls: Option<String>,
  decoder_precision: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  head_precision: Option<String>,
  capacity: u64,
  device_weight_bytes: BTreeMap<String, u64>,
  #[serde(flatten)]
  extra: BTreeMap<String, Value>,
}

fn assets(dir: &Path, capacity: u64) -> Result<Value> {
  let data = metadata(&dir.join("assets.json"))?;
  let entries = data["assets"]
    .as_object()
    .ok_or("Missing Qwen4 input assets")?;
  if data["checkpoint_revision"] != REVISION
    || data["capacity"] != capacity
    || entries.len() != INPUTS.len()
    || INPUTS.iter().any(|k| !entries.contains_key(*k))
  {
    return Err("Unexpected Qwen4 checkpoint, capacity or input asset list".into());
  }
  for key in &INPUTS[5..] {
    if entries[*key]["bytes"] != capacity * 64 * 2 {
      return Err(format!("Invalid rotary table length for {key}").into());
    }
  }
  Ok(data)
}

fn expected(v: &Value) -> Result<u64> {
  v.as_u64()
    .filter(|n| *n > 0)
    .ok_or_else(|| "Missing input length".into())
}

impl PackQwen4 {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    self.paths.package(&[], |stage| self.build(stage))
  }

  fn build(&self, stage: &mut Stage) -> Result<()> {
    let devices = if self.devices.is_empty() {
      card_order::FOUR_CARD_ORDER.map(str::to_owned).to_vec()
    } else {
      self.devices.clone()
    };
    if devices.len() != 4
      || devices.iter().collect::<BTreeSet<_>>().len() != 4
      || devices
        .iter()
        .any(|v| v.is_empty() || v.chars().any(char::is_whitespace))
    {
      return Err("Supply four distinct RK1828 device IDs".into());
    }
    let root = &self.paths.converted;
    if !root.join("reference/checkpoint/.verified").is_file() {
      return Err("Missing checkpoint verification record".into());
    }
    let precision = self.precision.to_ascii_lowercase();
    let label = self.precision.to_ascii_uppercase();
    let mut body = format!("specferry-qwen4-v2\t{label}\t128\n");
    let mut usage = [0u64; 4];
    for i in 0..40 {
      let card = i / 10;
      let device = &devices[card];
      let layer = format!("layer-{i:02}");
      let pre = format!("{layer}/pre");
      let post = format!("{layer}/post");
      if !qwen_delta_layer(i) {
        let source = root.join("attention-composition/compiled").join(&layer);
        if !source.join("artifacts.json").is_file()
          || !source.join("completed-weight-audit.json").is_file()
        {
          return Err(format!("Missing accepted attention conversion for {layer}").into());
        }
        let core = format!("{layer}/core");
        for (part, dest) in [
          ("w16a16/pre".into(), &pre),
          (format!("{precision}/core"), &core),
          (format!("{precision}/post"), &post),
        ] {
          usage[card] += stage.graph(&source.join(part), dest, 1 << 30)?;
        }
        writeln!(body, "attention\t{device}\t{pre}\t{core}\t{post}")?;
      } else {
        let source = root.join("delta-two-graph").join(&layer);
        require(
          &metadata(&source.join("compiled.json"))?,
          json!({"layer":i,"verified_checkpoint":true}),
          &layer,
        )?;
        for (part, dest) in [("pre", &pre), ("post", &post)] {
          usage[card] += stage.graph(&source.join(&precision).join(part), dest, 1 << 30)?;
        }
        // Reused exports can refer to another conversion directory.
        let source = source.join("host-delta.f32").canonicalize()?;
        let host = format!("{layer}/host-delta.f32");
        stage.link(&source, &host, file_size(&source)?)?;
        writeln!(body, "delta\t{device}\t{pre}\t{post}\t{host}")?;
      }
    }
    let ple = root.join("reference/reference-ple-layer1-host-fallback");
    let tail = root.join("reference/reference-ple-layer1-split-typed/tail");
    usage[0] += stage.graph(&ple.join("projections"), "ple/projections", 1 << 30)?;
    usage[0] += stage.graph(&tail, "ple/tail", 1 << 30)?;
    let mut scales = Vec::new();
    for part in ["key", "query", "conv"] {
      let path = ple.join(format!("export/norm_{part}_scale.f32"));
      if file_size(&path)? != 8192 * 4 {
        return Err(format!("Invalid Qwen4 PLE scale buffer for {part}").into());
      }
      scales.extend(fs::read(path)?);
    }
    stage.text("ple/scales.f32", scales)?;
    let output = root.join("qwen4-output");
    usage[3] += stage.graph(
      &output.join("diagnosis/mixer-manual"),
      "output/mixer",
      1 << 30,
    )?;
    usage[3] += stage.graph(&output.join("head"), "output/head", 1 << 30)?;
    body.push_str(
      "ple\tple/projections\tple/tail\tple/scales.f32\noutput\toutput/mixer\toutput/head\n",
    );
    stage.text("package.tsv", body)?;
    let src = root.join("input-assets");
    let info = assets(&src, 128)?;
    let meta = src.join("assets.json");
    stage.link(&meta, "input-assets/assets.json", file_size(&meta)?)?;
    for name in INPUTS {
      let key = format!("input-assets/{name}");
      let entry = &info["assets"][name];
      stage.link(
        &src.join(name),
        &key,
        entry["bytes"].as_u64().ok_or("Missing asset length")?,
      )?;
      stage.inherited.insert(key, expected(&entry["bytes"])?);
    }
    stage.json(
      "package.json",
      PackageInfo {
        checkpoint_revision: REVISION.into(),
        rknn3_toolkit_version: Some("1.2.0".into()),
        rknn3_runtime_version_tested_in_controls: Some("1.2.0".into()),
        decoder_precision: label,
        head_precision: Some("W6A16".into()),
        capacity: 128,
        device_weight_bytes: devices.into_iter().zip(usage).collect(),
        extra: BTreeMap::new(),
      },
    )
  }
}

impl PatchQwen4 {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    let inputs = [Some(self.base.as_path()), Some(self.inputs.as_path())];
    let mut report = self.paths.package(&inputs, |stage| self.build(stage))?;
    report.summary["partial"] = json!(true);
    report.summary["requires_base"] = json!(self.base);
    Ok(report)
  }

  fn replace(
    &self,
    stage: &mut Stage,
    source: &Path,
    name: &str,
    size: u64,
    length: &Value,
  ) -> Result<()> {
    let dest = stage.root.join(name);
    fs::create_dir_all(dest.parent().unwrap())?;
    if file_size(source)? != size || fs::copy(source, &dest)? != size {
      return Err(format!("Invalid replacement file for {name}").into());
    }
    stage.inherited.insert(name.into(), expected(length)?);
    Ok(())
  }

  fn build(&self, stage: &mut Stage) -> Result<()> {
    if !matches!(self.capacity, 512 | 1024 | 2048) {
      return Err("Expected Qwen4 C512, C1024 or C2048".into());
    }
    stage.overlay = manifest::verified(
      &self.base,
      &["package.tsv", "package.json", "input-assets/assets.json"],
    )?;
    let mut info: PackageInfo = serde_json::from_str(&read(&self.base.join("package.json"))?)?;
    let text = read(&self.base.join("package.tsv"))?;
    let mut rows: Vec<String> = text.lines().map(str::to_owned).collect();
    let precision = &info.decoder_precision;
    if info.checkpoint_revision != REVISION
      || info.capacity != 128
      || rows.len() != 43
      || !matches!(precision.as_str(), "W4A16" | "W6A16" | "W8A16")
      || rows[0] != format!("specferry-qwen4-v2\t{precision}\t128")
      || info.device_weight_bytes.len() != 4
    {
      return Err("Expected the original four-card Qwen4 C128 package".into());
    }
    rows[0] = format!("specferry-qwen4-v2\t{precision}\t{}", self.capacity);
    info.capacity = self.capacity;
    let old = assets(&self.base.join("input-assets"), 128)?;
    let new = assets(&self.inputs, self.capacity)?;
    if old.get("checkpoint_shards").is_none()
      || old["checkpoint_shards"] != new["checkpoint_shards"]
    {
      return Err("Input assets do not match the original checkpoint shards".into());
    }
    for name in INPUTS {
      let key = format!("input-assets/{name}");
      let entry = &new["assets"][name];
      if name.starts_with("rotary-") {
        self.replace(
          stage,
          &self.inputs.join(name),
          &key,
          self.capacity * 64 * 2,
          &entry["bytes"],
        )?;
      } else if entry != &old["assets"][name]
        || stage.overlay.get(&key) != Some(&expected(&entry["bytes"])?)
      {
        return Err(format!("Unchanged asset {name} does not match the base package").into());
      }
    }
    fs::copy(
      self.inputs.join("assets.json"),
      stage.root.join("input-assets/assets.json"),
    )?;
    for i in (3..40).step_by(4) {
      let layer = format!("layer-{i:02}");
      let fields: Vec<_> = rows[i + 1].split('\t').collect();
      let ["attention", device, _, core, _] = fields.as_slice() else {
        return Err(format!("Invalid Qwen4 attention row for {layer}").into());
      };
      if *core != format!("{layer}/core") {
        return Err(format!("Unexpected Qwen4 attention path for {layer}").into());
      }
      let dir = self.paths.converted.join(&layer);
      require(
        &metadata(&dir.join("manifest.json"))?,
        json!({"layer":i,
        "capacity":self.capacity,"checkpoint_revision":REVISION}),
        &layer,
      )?;
      let path = dir.join(precision.to_ascii_lowercase()).join("core");
      let sizes = metadata(&path.join("sizes.json"))?;
      for file in GRAPH_FILES {
        let src = path.join(file);
        let n = file_size(&src)?;
        if n > 1 << 30 {
          return Err(format!("Oversized replacement {file} for {layer}").into());
        }
        self.replace(stage, &src, &format!("{core}/{file}"), n, &sizes[file])?;
      }
      let weight = info
        .device_weight_bytes
        .get_mut(*device)
        .ok_or("Unknown Qwen4 device")?;
      let previous = weight_size(&self.base.join(core))?;
      let replacement = weight_size(&path)?;
      *weight = weight
        .checked_sub(previous)
        .and_then(|n| n.checked_add(replacement))
        .ok_or("Invalid Qwen4 device weight budget")?;
    }
    stage.text("package.tsv", rows.join("\n") + "\n")?;
    stage.json("package.json", info)
  }
}

#[cfg(test)]
mod tests {
  use super::super::tests::{sparse, write, Scratch};
  use super::*;

  fn graph(dir: &Path, payload: &[u8]) {
    for file in GRAPH_FILES {
      write(&dir.join(file), payload);
    }
  }

  fn fixture(tmp: &Scratch) -> (PackQwen4, PatchQwen4) {
    let src = tmp.0.join("source");
    let cores = tmp.0.join("cores");
    let inputs = tmp.0.join("inputs");
    let base = tmp.0.join("base");
    write(&src.join("reference/checkpoint/.verified"), "");
    for i in 0..40 {
      let layer = format!("layer-{i:02}");
      if i % 4 == 3 {
        let d = src.join("attention-composition/compiled").join(&layer);
        write(&d.join("artifacts.json"), "{}");
        write(&d.join("completed-weight-audit.json"), "{}");
        graph(&d.join("w16a16/pre"), b"p");
        graph(&d.join("w8a16/core"), b"old");
        graph(&d.join("w8a16/post"), b"p");
        let d = cores.join(&layer);
        let new = d.join("w8a16/core");
        graph(&new, b"longer");
        let bytes = file_size(&new.join("model.rknn")).unwrap();
        write(
          &new.join("sizes.json"),
          json!({"model.rknn":bytes,"model.weight":bytes}).to_string(),
        );
        write(
          &d.join("manifest.json"),
          json!({"layer":i,"capacity":512,
          "checkpoint_revision":REVISION})
          .to_string(),
        );
      } else {
        let d = src.join("delta-two-graph").join(&layer);
        write(
          &d.join("compiled.json"),
          json!({"layer":i,"verified_checkpoint":true}).to_string(),
        );
        graph(&d.join("w8a16/pre"), b"x");
        graph(&d.join("w8a16/post"), b"x");
        write(&d.join("host-delta.f32"), "host");
      }
    }
    let ple = src.join("reference/reference-ple-layer1-host-fallback");
    graph(&ple.join("projections"), b"x");
    graph(
      &src.join("reference/reference-ple-layer1-split-typed/tail"),
      b"x",
    );
    graph(&src.join("qwen4-output/diagnosis/mixer-manual"), b"x");
    graph(&src.join("qwen4-output/head"), b"x");
    for (n, key) in ["key", "query", "conv"].into_iter().enumerate() {
      write(
        &ple.join(format!("export/norm_{key}_scale.f32")),
        vec![n as u8; 8192 * 4],
      );
    }
    let mut assets = json!({});
    for (capacity, dir) in [(128, src.join("input-assets")), (512, inputs.clone())] {
      for name in INPUTS {
        let path = dir.join(name);
        if name.starts_with("rotary-") {
          sparse(&path, capacity * 128);
        } else if capacity == 128 {
          write(&path, "retained");
        } else {
          continue;
        }
        assets[name] = json!({"bytes":file_size(&path).unwrap()});
      }
      let info = json!({"checkpoint_revision":REVISION,"capacity":capacity,"assets":assets,
        "checkpoint_shards":{}});
      write(&dir.join("assets.json"), info.to_string());
    }
    (
      PackQwen4 {
        paths: Paths {
          converted: src,
          output: base.clone(),
        },
        precision: "w8a16".into(),
        devices: vec![],
      },
      PatchQwen4 {
        paths: Paths {
          converted: cores,
          output: tmp.0.join("patch"),
        },
        base,
        inputs,
        capacity: 512,
      },
    )
  }

  #[test]
  fn compact_upgrade_keeps_base_payload_and_full_destination_manifest() {
    let temp = Scratch::new("qwen4");
    let (pack, mut patch) = fixture(&temp);
    assert_eq!(pack.run().unwrap().summary["payload_files"], 229);
    let full = patch.run().unwrap();
    assert_eq!(full.summary["partial"], true);
    assert_eq!(full.summary["payload_files"], 25);
    let out = &patch.paths.output;
    assert!(!out.join("input-assets/token-embedding.bf16").exists());
    assert!(manifest::verify(out).is_err());
    let base = &patch.base;
    assert_eq!(manifest::verify(base).unwrap(), 229);
    assert!(read(&base.join("package.tsv"))
      .unwrap()
      .starts_with("specferry-qwen4-v2\tW8A16\t128\n"));
    assert!(read(&out.join("package.tsv"))
      .unwrap()
      .starts_with("specferry-qwen4-v2\tW8A16\t512\n"));
    let sums = read(&out.join("payload.tsv")).unwrap();
    assert_eq!(sums.lines().count(), 229);
    for line in sums.lines() {
      let (expected, name) = line.split_once('\t').unwrap();
      let root = if out.join(name).exists() { out } else { base };
      assert_eq!(file_size(&root.join(name)).unwrap().to_string(), expected);
    }
    let data: PackageInfo =
      serde_json::from_str(&read(&out.join("package.json")).unwrap()).unwrap();
    // 60 bytes of new cores, plus 80 bytes of pre/post and four endpoint weights.
    assert_eq!(data.device_weight_bytes.values().sum::<u64>(), 60 + 80 + 4);
    assert!(patch.run().is_err());
    patch.paths.output = temp.0.join("invalid");
    write(
      &patch.paths.converted.join("layer-03/w8a16/core/model.rknn"),
      "bad",
    );
    assert!(patch
      .run()
      .err()
      .unwrap()
      .to_string()
      .contains("Size mismatch"));
    assert!(!patch.paths.output.exists());
    patch.capacity = 4096;
    assert!(patch.run().is_err());
  }

  #[test]
  fn duplicate_cards_missing_audits_and_invalid_inputs_do_not_publish() {
    let temp = Scratch::new("qwen4-invalid");
    let (mut pack, _) = fixture(&temp);
    pack.devices = vec!["0".into(); 4];
    assert!(pack.run().is_err());
    pack.devices.clear();
    let src = &pack.paths.converted;
    let audit = src.join("attention-composition/compiled/layer-03/completed-weight-audit.json");
    fs::remove_file(&audit).unwrap();
    assert!(pack.run().is_err());
    write(&audit, "{}");
    write(&src.join("input-assets/token-embedding.bf16"), "truncated");
    let error = pack.run().err().unwrap().to_string();
    assert!(error.contains("Invalid tensor size") && error.ends_with("token-embedding.bf16"));
    assert!(!pack.paths.output.exists());
  }
}
