//! Assemble one immutable SoC deployment from checked inputs, then publish atomically.
use super::{identity, opt, publication_id, qwen, sdk};
use crate::deploy::{preparation, publish};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{read_json, write_json, Dtype},
  qwen_plan, Result,
};
use specferry_supervise::np101::package::{stamp, Entry, Package};
use std::{
  collections::BTreeMap,
  fs,
  os::unix::fs::{MetadataExt, PermissionsExt},
  path::{Component, Path, PathBuf},
};

#[derive(Args)]
pub struct Prepare {
  /// Preparation JSON. Relative paths resolve against the configuration file.
  #[arg(long)]
  config: PathBuf,
  /// New directory. A published bundle cannot be overwritten.
  #[arg(long)]
  output: PathBuf,
}

struct Stage<'a> {
  root: &'a Path,
  files: BTreeMap<String, Entry>,
  payload: u64,
}

impl Stage<'_> {
  fn add(&mut self, source: &Path, name: &str, executable: bool) -> Result<()> {
    if self.files.contains_key(name)
      || name.is_empty()
      || name.split('/').any(|s| {
        s.is_empty() || !matches!(Path::new(s).components().next(), Some(Component::Normal(_)))
      })
    {
      return Err(format!("Duplicate or invalid bundle entry {name}").into());
    }
    let before = stamp(source)?;
    let dest = self.root.join(name);
    fs::create_dir_all(dest.parent().ok_or("Missing payload parent")?)?;
    let bytes = fs::copy(source, &dest)?;
    if before != stamp(source)? || before[2] != bytes {
      return Err(format!("Input changed during staging: {}", source.display()).into());
    }
    fs::set_permissions(
      dest,
      fs::Permissions::from_mode(if executable { 0o755 } else { 0o644 }),
    )?;
    self.payload = self
      .payload
      .checked_add(bytes)
      .ok_or("Bundle size overflow")?;
    self
      .files
      .insert(name.to_owned(), Entry { bytes, executable });
    Ok(())
  }

  fn headers(&mut self, sdk: &Path) -> Result<()> {
    let headers = sdk.join("include/CL");
    if !headers.join("cl_viv_vx_ext.h").is_file() {
      return Err("Missing NP101 OpenCL extension header".into());
    }
    for e in fs::read_dir(&headers)? {
      let path = e?.path();
      let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Invalid header file name")?;
      self.add(&path, &format!("runtime/include/CL/{name}"), false)?;
      // The vendor OpenCL compiler searches both its working directory and include/CL.
      if name.ends_with(".h") {
        self.add(&path, &format!("runtime/{name}"), false)?;
      }
    }
    Ok(())
  }

  fn request(&mut self, request: &Path, family: &str) -> Result<()> {
    let inputs: &[&str] = match family {
      "opt" => &[
        "model.json",
        "components.json",
        "requests.txt",
        "expected.txt",
      ],
      "qwen3_5" => &["components.txt", "policy.txt", "tokens.txt"],
      _ => return Err("Unknown model family".into()),
    };
    for name in ["request.json", "reference.json", "run-options.json"]
      .iter()
      .chain(inputs)
    {
      self.add(&request.join(name), &format!("request/{name}"), false)?;
    }
    for e in fs::read_dir(request)? {
      let path = e?.path();
      let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Invalid request file name")?;
      if name.starts_with("expected.") && name.ends_with(".bin") {
        self.add(&path, &format!("request/{name}"), false)?;
      }
    }
    Ok(())
  }
}

impl Prepare {
  pub fn run(&self) -> Result<Value> {
    let config = read_json(&self.config)?;
    preparation::validate(config.clone())?;
    let base = self.config.parent().ok_or("Missing configuration parent")?;
    let path = |key: &str| -> Result<PathBuf> {
      Ok(
        base
          .join(
            config[key]
              .as_str()
              .ok_or_else(|| format!("Missing {key}"))?,
          )
          .canonicalize()?,
      )
    };
    let family = config["model_family"]
      .as_str()
      .ok_or("Missing model family")?;
    let binary = path("binary")?;
    let deployment = path("deployment")?;
    let model = path("package")?;
    let request = path("request")?;
    let system = path("sdk")?;
    let libraries = system.join("drivers");
    let expected = sdk(identity::SOC_PROFILE, &libraries)?;
    let options = read_json(&request.join("run-options.json"))?;
    let (program, model_id, graphs) = match family {
      "opt" => {
        let plan = opt::validate_soc_request(&request)?;
        let weights = opt::verify_export(&deployment)?;
        let package = opt::verify_package(&model, &weights, &libraries)?;
        package.resolve(&plan.options)?;
        let dtype = package
          .graph("fullgraph", None)
          .and_then(|g| g.metadata.cache_dtype)
          .unwrap_or(Dtype::F32);
        if package.sdk != expected
          || package.pack_id != plan.options.pack_id
          || package.capacity != plan.config.decoder.capacity
          || plan.options.package.as_deref() != Some(Path::new("model"))
          || read_json(&request.join("reference.json"))?["cache_dtype"]
            != serde_json::to_value(dtype)?
        {
          return Err("OPT request, cache or SoC SDK differs from graph package".into());
        }
        let mut names = vec!["manifest.json".to_owned()];
        names.extend(package.graphs.into_iter().map(|g| g.path));
        ("specferry_opt_graph_generate", publication_id()?, names)
      }
      "qwen3_5" => {
        let summary = qwen::validate_package(&deployment, &model, &request, "soc")?;
        if summary["sdk"] != serde_json::to_value(&expected)? {
          return Err("Qwen graphs and SoC SDK differ".into());
        }
        if let Some(requested) = config.get("request_options") {
          let selected = qwen_plan::Options::preparation(requested)?;
          if summary["options"] != serde_json::to_value(selected)? {
            return Err("Prepared Qwen options differ from request".into());
          }
        }
        let names = serde_json::from_value::<Vec<String>>(summary["files"].clone())?;
        let id = summary["model_id"]
          .as_str()
          .ok_or("Missing Qwen model publication ID")?;
        ("specferry_qwen_generate", id.to_owned(), names)
      }
      _ => return Err("Unknown model family".into()),
    };
    let supervisor = binary.with_file_name("specferry_supervise");
    let same_file = |m: fs::Metadata| (m.dev(), m.ino());
    if binary.file_name() != Some(std::ffi::OsStr::new(program))
      || same_file(fs::metadata(&binary)?) == same_file(fs::metadata(&supervisor)?)
    {
      return Err(
        format!("Expected distinct {program} and specferry_supervise executables").into(),
      );
    }
    let linux = config["linux_memory_mib"].as_u64().unwrap_or(640);
    let reserve = config["linux_memory_reserve_mib"].as_u64().unwrap_or(64);
    let start = 0x40000000u64 + (linux << 20);
    let id = publication_id()?;
    if let Some(parent) = self.output.parent() {
      fs::create_dir_all(parent)?;
    }
    publish(&self.output, |dir| {
      let mut stage = Stage {
        root: dir,
        files: BTreeMap::new(),
        payload: 0,
      };
      stage.add(&binary, &format!("bin/{program}"), true)?;
      stage.add(&supervisor, "bin/specferry_supervise", true)?;
      stage.headers(&system)?;
      stage.request(&request, family)?;
      for name in ["weights.index", "deployment-manifest.json", "weights.bin"] {
        stage.add(&deployment.join(name), &format!("weights/{name}"), false)?;
      }
      for name in graphs {
        stage.add(&model.join(&name), &format!("model/{name}"), false)?;
      }
      let doc = json!({
        "schema_version":2,"target":identity::SOC_PROFILE,
        "bundle_id":id,"model_id":model_id,"pack_id":options["pack_id"],
        "supervisor_implementation":"rust-process-v2","model_family":family,
        "files":stage.files,"payload_bytes":stage.payload,"sdk":expected,
        "driver_parameters":{"contiguousBase":start,"contiguousSize":0xf0000000u64-start,
          "stuckDump":1},"linux_memory_reserve_mib":reserve,"request_options":options
      });
      write_json(&dir.join("bundle.json"), &doc)?;
      Package::local(dir)?;
      Ok(
        json!({"path":self.output,"bundle_id":id,"pack_id":options["pack_id"],
      "model_family":family,"files":stage.files.len(),"payload_bytes":stage.payload}),
      )
    })
  }
}
