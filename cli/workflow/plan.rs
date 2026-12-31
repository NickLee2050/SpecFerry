use super::{
  error, identifier,
  registry::{overlay, read, strings, Catalog},
};
use crate::{
  common::{Query, Report},
  config::Mode,
  scheduler,
};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
  collections::BTreeMap,
  path::{Path, PathBuf},
};

#[derive(Subcommand)]
pub enum Compile {
  /// Export a complete model or selected layers and components.
  Model(Request),
  /// Compile an isolated operator with a trusted exporter.
  Operator(Request),
  /// Build a runtime or compiler smoke test.
  #[command(mut_args = program_help)]
  Program(Request),
}

const BUILD_PROGRAMS: [&str; 3] = ["runtime", "device-checks", "compiler-smoke"];

fn program_help(arg: clap::Arg) -> clap::Arg {
  match arg.get_id().as_str() {
    "name" => arg.help("Program to build").value_parser(BUILD_PROGRAMS),
    "debug" => arg.hide(false),
    "devices" | "backend" | "precision" | "layers" | "component" | "tokens_per_pass"
    | "shape_mode" | "context_capacity" | "cores" | "workload" | "mode" | "enable_profiling"
    | "artifact" | "build_tag" | "from_job" | "output_name" | "script" | "export_request"
    | "memory_mib" | "scratch_mib" | "package_mib" => arg.hide(true),
    _ => arg,
  }
}
impl Compile {
  pub fn run(&self, root: &Path) -> Query<Report> {
    match self {
      Self::Model(r) => r.run(root, "models", "compile"),
      Self::Operator(r) => r.run(root, "operators", "compile"),
      Self::Program(r) => r.run(root, "programs", "compile"),
    }
  }
}

#[derive(Args, Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub struct Settings {
  /// Target names, separated by commas or repeated.
  #[arg(long = "target", value_delimiter = ',')]
  pub targets: Vec<String>,
  #[arg(long = "on-compile-host", visible_alias = "compile-host")]
  pub compile_host: Option<String>,
  #[arg(long="with-backend",visible_alias="backend",value_parser=["specferry","llm-session"])]
  pub backend: Option<String>,
  #[arg(long = "on-device", visible_alias = "device", value_delimiter = ',')]
  pub devices: Vec<String>,
  #[arg(long = "with-precision", visible_alias = "precision")]
  pub precision: Option<String>,
  /// Inclusive layer or interval, e.g. 0-3.
  #[arg(long)]
  pub layers: Option<String>,
  #[arg(long)]
  pub component: Option<String>,
  #[arg(long,value_parser=["static","dynamic"])]
  pub shape_mode: Option<String>,
  /// Static: one build per size. Dynamic: one build for all sizes.
  #[arg(long, value_delimiter = ',')]
  pub tokens_per_pass: Vec<u32>,
  #[arg(long)]
  pub context_capacity: Option<u32>,
  /// Core counts to compare. Independent of compiler parallelism.
  #[arg(long, value_delimiter = ',')]
  pub cores: Vec<u32>,
  #[arg(long,value_parser=["rust"])]
  pub implementation: Option<String>,
  #[arg(long = "with-workload", visible_alias = "workload")]
  pub workload: Option<String>,
  #[arg(long,value_parser=["grouped","independent","compare"])]
  pub mode: Option<String>,
  #[arg(long)]
  pub enable_profiling: bool,
}

#[derive(Args, Default)]
pub struct Request {
  /// Catalog name. Optional when a unique artifact supplies it.
  #[arg(long)]
  name: Option<String>,
  #[command(flatten)]
  options: Settings,
  /// Build a runtime in Debug mode. Defaults to Release.
  #[arg(long, hide = true)]
  debug: bool,
  /// TOML defaults with optional [target-options.<target>] overrides.
  #[arg(long)]
  plan: Option<PathBuf>,
  #[arg(long="with-artifact",visible_alias="artifact",conflicts_with_all=["from_job","build_tag"])]
  artifact: Option<String>,
  #[arg(long, conflicts_with = "from_job")]
  build_tag: Option<String>,
  #[arg(long)]
  from_job: Option<String>,
  #[arg(long, requires = "from_job")]
  output_name: Option<String>,
  #[arg(long)]
  tag: Vec<String>,
  #[arg(long)]
  job_name: Option<String>,
  #[arg(long)]
  depends_on: Vec<String>,
  #[arg(long = "in-queue", visible_alias = "queue")]
  queue: Option<String>,
  /// One-based pending queue position.
  #[arg(long)]
  position: Option<std::num::NonZeroUsize>,
  /// Trusted exporter that creates package/payload.tsv on the compiler.
  #[arg(long,group="exporter",requires_all=["scratch_mib","package_mib","memory_mib"])]
  pub(super) script: Option<PathBuf>,
  /// Built-in RK1828 export request JSON. Output is relative to the new package.
  #[arg(long,group="exporter",requires_all=["scratch_mib","package_mib","memory_mib"])]
  pub(super) export_request: Option<PathBuf>,
  #[arg(long, requires = "exporter")]
  pub(super) memory_mib: Option<std::num::NonZeroU64>,
  #[arg(long, requires = "exporter")]
  pub(super) scratch_mib: Option<std::num::NonZeroU64>,
  #[arg(long, requires = "exporter")]
  pub(super) package_mib: Option<std::num::NonZeroU64>,
  /// Submit without starting a worker.
  #[arg(long,conflicts_with_all=["dry_run","background"])]
  enqueue: bool,
  /// Start an independent user service and return the job names.
  #[arg(long, conflicts_with = "dry_run")]
  background: bool,
  /// Preview only. Never contact a host or write queue state.
  #[arg(long)]
  dry_run: bool,
  #[arg(long)]
  request_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Task {
  pub action: String,
  pub kind: String,
  pub name: String,
  pub target: String,
  pub adapter: String,
  pub settings: Settings,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub build_mode: Option<Mode>,
  pub sources: BTreeMap<String, String>,
  pub tags: Vec<String>,
  pub dependencies: Vec<String>,
  pub artifact: Option<String>,
  pub origin: Option<String>,
  pub executor: Executor,
  pub blocked: Option<String>,
}

impl Task {
  pub(crate) fn local_build_mode(&self) -> Mode {
    self.build_mode.unwrap_or(Mode::Release)
  }
}

pub(crate) type FileIdentity = (u64, u64, u64, i64, i64);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) enum Executor {
  Build,
  Remote {
    script: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    export: Option<Value>,
    memory: u64,
    scratch: u64,
    package: u64,
  },
  Schedule {
    profile: String,
    supervisor: PathBuf,
    requests: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    preview: Option<Value>,
    deployment: String,
    files: Vec<PathBuf>,
    signatures: Vec<Option<FileIdentity>>,
    package: Option<PathBuf>,
  },
  NativeGemm,
  CliVersion,
  Unavailable,
}

fn unique<T: PartialEq>(vals: &mut Vec<T>) {
  let mut out = Vec::new();
  for item in vals.drain(..) {
    if !out.contains(&item) {
      out.push(item)
    }
  }
  *vals = out
}

fn validate(settings: &Settings, definition: &Value) -> Query<()> {
  let s = settings;
  if let Some(range) = &s.layers {
    let (a, b) = range.split_once('-').unwrap_or((range, range));
    let (a, b) = (
      a.parse::<u64>().map_err(error)?,
      b.parse::<u64>().map_err(error)?,
    );
    if a > b || definition["layers"].as_u64().is_none_or(|n| b >= n) {
      return Err(format!("Layer interval outside declared model: {range}"));
    }
  }
  if let Some(part) = &s.component {
    if !strings(&definition["components"])?.contains(part) {
      return Err(format!("Unknown component: {part}"));
    }
  }
  if s.cores.contains(&0)
    || s.tokens_per_pass.contains(&0)
    || s.context_capacity == Some(0)
    || s
      .tokens_per_pass
      .iter()
      .any(|m| s.context_capacity.is_some_and(|c| *m > c))
  {
    return Err("Require positive dimensions and tokens-per-pass <= context-capacity".into());
  }
  for (v, choices) in [
    (&s.backend, &["specferry", "llm-session"][..]),
    (&s.mode, &["grouped", "independent", "compare"]),
    (&s.shape_mode, &["static", "dynamic"]),
    (&s.implementation, &["rust"]),
  ] {
    if v.as_ref().is_some_and(|x| !choices.contains(&x.as_str())) {
      return Err(format!("Expected one of {choices:?}"));
    }
  }
  if let Some(p) = &s.precision {
    identifier(p)?
  }
  if s.shape_mode.is_some() && s.tokens_per_pass.is_empty() {
    return Err("Missing tokens-per-pass".into());
  }
  Ok(())
}

fn merge_settings(layers: &[(&str, &Value)]) -> Query<(Settings, BTreeMap<String, String>)> {
  let mut result = json!({});
  let mut sources = BTreeMap::new();
  for (source, table) in layers {
    if table.is_null() {
      continue;
    }
    for (key, val) in table.as_object().ok_or("Expected settings table")? {
      if val.is_null()
        || (*source == "cli" && (val == false || val.as_array().is_some_and(Vec::is_empty)))
      {
        continue;
      }
      result[key] = val.clone();
      sources.insert(key.clone(), source.to_string());
    }
  }
  Ok((serde_json::from_value(result).map_err(error)?, sources))
}

fn shapes(s: &Settings) -> Vec<Settings> {
  let mut out = vec![];
  let widths = if s.shape_mode.as_deref() == Some("dynamic") || s.tokens_per_pass.is_empty() {
    vec![s.tokens_per_pass.clone()]
  } else {
    s.tokens_per_pass.iter().map(|n| vec![*n]).collect()
  };
  for width in widths {
    for i in 0..s.cores.len().max(1) {
      let mut t = s.clone();
      t.tokens_per_pass = width.clone();
      t.cores = s.cores.get(i).copied().into_iter().collect();
      out.push(t);
    }
  }
  out
}

impl Request {
  pub fn run(&self, root: &Path, kind: &str, action: &str) -> Query<Report> {
    let db = Catalog::load(root)?;
    let queue = self.queue.as_deref().unwrap_or(action);
    identifier(queue)?;
    let tasks = self.prepare(root, &db, kind, action)?;
    scheduler::submit(
      root,
      tasks,
      scheduler::Submission {
        queue,
        name: self.job_name.as_deref(),
        position: self.position.map(|n| n.get()),
        preview: self.dry_run,
        background: self.background,
        enqueue: self.enqueue,
        request: self.request_id.as_deref(),
      },
    )
  }

  /// Use the same defaults, immutable settings and executor checks as bench.
  /// Inspecting a deployment never reads or reserves a queue position.
  pub(super) fn preview_deployment(
    root: &Path,
    db: &Catalog,
    id: &str,
    workload: Option<&str>,
  ) -> Query<Task> {
    let row = &db.0["artifacts"][id];
    let target = row["target"].as_str().ok_or("Missing deployment target")?;
    db.check("artifacts", id, target)?;
    let kind = row["kind"].as_str().unwrap_or("models");
    if !matches!(kind, "models" | "operators" | "programs") {
      return Err(format!("Unknown artifact kind: {kind}"));
    }
    let request = Self {
      options: Settings {
        targets: vec![target.into()],
        workload: workload.map(String::from),
        ..Default::default()
      },
      artifact: Some(id.into()),
      dry_run: true,
      ..Default::default()
    };
    request
      .prepare(root, db, kind, "bench")?
      .pop()
      .ok_or_else(|| "No benchmark plan for this deployment".into())
  }

  fn prepare(&self, root: &Path, db: &Catalog, kind: &str, action: &str) -> Query<Vec<Task>> {
    for s in self
      .tag
      .iter()
      .chain(self.job_name.iter())
      .chain(self.request_id.iter())
    {
      identifier(s)?;
    }
    if self.export_request.is_some() && (action != "compile" || kind != "models") {
      return Err("--export-request requires compile model".into());
    }
    if self.script.is_some() && action != "compile" {
      return Err("Exporters require compile".into());
    }
    if action == "compile"
      && (self.artifact.is_some() || self.from_job.is_some() || self.build_tag.is_some())
    {
      return Err("Artifact inputs require bench".into());
    }
    let mut plan = match &self.plan {
      None => json!({}),
      Some(p) => read(&p.canonicalize().map_err(error)?)?,
    };
    let per_target = plan
      .as_object_mut()
      .ok_or("Expected TOML plan")?
      .remove("target-options")
      .unwrap_or(json!({}));
    let cli = serde_json::to_value(&self.options).map_err(error)?;
    let local = crate::config::settings(root)?;
    let rk_host = crate::build::rk1828::host(&local);
    let local = serde_json::to_value(local.get("workflow")).map_err(error)?;
    for table in [&per_target, &local["target-options"]] {
      if table.is_null() {
        continue;
      }
      for (key, section) in table.as_object().ok_or("Expected target-options table")? {
        if db.resolve("targets", key)? != *key || section.get("targets").is_some() {
          return Err(format!(
            "Use canonical target-options.{key} without nested targets"
          ));
        }
        serde_json::from_value::<Settings>(section.clone()).map_err(error)?;
      }
    }
    let mut targets = db.targets(&self.options.targets)?;
    if targets.is_empty() {
      let values = if plan.get("targets").is_some() {
        &plan["targets"]
      } else {
        &local["targets"]
      };
      targets = db.targets(&strings(values)?)?;
    }
    let mut inputs = vec![];
    if let Some(tag) = &self.build_tag {
      for (key, row) in db.entries("artifacts")? {
        if strings(&row["tags"])?.contains(tag) {
          inputs.push((key.to_string(), row.clone()))
        }
      }
      if inputs.is_empty() {
        return Err(format!("No artifacts for tag {tag}"));
      }
    } else if let Some(key) = &self.artifact {
      let id = db.resolve("artifacts", key)?;
      inputs.push((id.clone(), db.0["artifacts"][id].clone()));
    } else if let Some(job) = &self.from_job {
      let input = scheduler::producer(root, job, self.output_name.as_deref())?;
      inputs.push(input);
    }
    let name = match &self.name {
      Some(n) => db.resolve(kind, n)?,
      None => {
        let mut names = inputs
          .iter()
          .filter_map(|(_, v)| v["name"].as_str())
          .collect::<Vec<_>>();
        unique(&mut names);
        if names.len() != 1 {
          return Err("Supply --name or a unique artifact".into());
        }
        db.resolve(kind, names[0])?
      }
    };
    if action == "compile" && kind == "programs" && !BUILD_PROGRAMS.contains(&name.as_str()) {
      return Err("Unsupported build target".into());
    }
    if targets.is_empty() {
      let set = inputs
        .iter()
        .filter_map(|(_, v)| v["target"].as_str().map(String::from))
        .collect::<Vec<_>>();
      targets = db.targets(&set)?;
      if targets.len() != 1 {
        return Err("Specify --target or configure an explicit target list".into());
      }
    }
    if targets.len() > 1
      && (!self.options.devices.is_empty()
        || !strings(&plan["devices"])?.is_empty()
        || action == "bench" && !strings(&local["devices"])?.is_empty())
    {
      return Err("Set devices under [target-options.<target>] for multiple targets".into());
    }
    if inputs
      .iter()
      .any(|(_, v)| v["name"] != name || v["kind"].as_str().unwrap_or("models") != kind)
    {
      return Err("Artifact belongs to another object".into());
    }
    if inputs.len() == 1 && targets.len() == 1 && inputs[0].1["target"] != targets[0] {
      return Err("Artifact target mismatch".into());
    }
    let mut tasks = vec![];
    for target in targets {
      let definition = &db.0[kind][&name];
      let target_def = &db.0["targets"][&target];
      let adapter = target_def["adapter"]
        .as_str()
        .ok_or("Missing target adapter")?;
      let matching: Vec<_> = inputs
        .iter()
        .filter(|(_, v)| v["target"] == target)
        .collect();
      let mut defaults = local.clone();
      if let Some(obj) = defaults.as_object_mut() {
        obj.remove("target-options");
        obj.remove("targets");
      }
      if defaults.is_null() {
        defaults = json!({})
      }
      overlay(&mut defaults, &local["target-options"][&target]);
      // A single machine configuration supplies defaults for both stages.
      if let Some(table) = defaults.as_object_mut() {
        if action == "compile" {
          for key in ["devices", "workload", "mode", "enable-profiling"] {
            table.remove(key);
          }
        } else {
          table.remove("compile-host");
          table.remove("implementation");
        }
      }
      let mut settings = plan.clone();
      settings.as_object_mut().unwrap().remove("targets");
      overlay(&mut settings, &per_target[&target]);
      let (mut s, mut sources) = merge_settings(&[
        ("target", &target_def["defaults"]),
        ("object", &definition["defaults"]),
        ("local", &defaults),
        ("plan", &settings),
        ("cli", &cli),
      ])?;
      if action == "bench" && s.compile_host.is_some() {
        return Err("Use --device for bench".into());
      }
      if action == "compile"
        && (!s.devices.is_empty() || s.workload.is_some() || s.mode.is_some() || s.enable_profiling)
      {
        return Err("Runtime options require bench".into());
      }
      if s.implementation.is_some() && (kind != "programs" || action != "compile") {
        return Err("--implementation applies to compile program".into());
      }
      if kind != "models" && (s.layers.is_some() || s.component.is_some()) {
        return Err("Layer selection requires a model".into());
      }
      unique(&mut s.cores);
      unique(&mut s.tokens_per_pass);
      unique(&mut s.devices);
      if s.devices.iter().any(|d| d.is_empty()) {
        return Err("Empty device name".into());
      }
      s.targets = vec![target.clone()];
      sources.remove("targets");
      if action == "compile" && s.compile_host.is_none() {
        let host = if kind == "programs" && matches!(name.as_str(), "runtime" | "device-checks") {
          if adapter == "rk1828" {
            rk_host.clone()?
          } else {
            "local"
          }
        } else {
          crate::remote::HOST
        };
        s.compile_host = Some(host.into());
        sources.insert("compile-host".into(), "default".into());
      }
      let runtime = action == "compile"
        && kind == "programs"
        && matches!(name.as_str(), "runtime" | "device-checks");
      if self.debug && !runtime {
        return Err("--debug requires a runtime build".into());
      }
      if let Some(load) = &mut s.workload {
        *load = db.resolve("workloads", load)?;
      }
      for i in 0..matching.len().max(1) {
        let mut selected = s.clone();
        let mut origins = sources.clone();
        let mut tags = self.tag.clone();
        let mut artifact = None;
        if let Some((id, meta)) = matching.get(i) {
          // An old hybrid artifact may still carry the final stage's backend.
          // Reject a requested pure backend before inheriting that catalog label.
          if action == "bench" && s.backend.is_some() && super::binding::mixed_profile(meta) {
            return Err(format!(
              "{id}: hybrid deployment cannot satisfy a pure backend"
            ));
          }
          artifact = Some(id.clone());
          tags.extend(strings(&meta["tags"])?);
          let mut values = serde_json::to_value(&selected).map_err(error)?;
          for (key, val) in meta["settings"]
            .as_object()
            .ok_or("Missing artifact settings")?
          {
            if key == "targets"
              || key == "compile-host"
              || val.is_null()
              || val.as_array().is_some_and(Vec::is_empty)
            {
              continue;
            }
            if origins.contains_key(key) && values[key] != *val {
              return Err(format!("{id}: immutable {key} mismatch"));
            }
            values[key] = val.clone();
            origins.insert(key.clone(), format!("artifact:{id}"));
          }
          selected = serde_json::from_value(values).map_err(error)?;
        }
        unique(&mut tags);
        validate(&selected, definition)?;
        let variants = if action == "bench" {
          vec![selected]
        } else {
          shapes(&selected)
        };
        for variant in variants {
          let mut task = Task {
            action: action.into(),
            kind: kind.into(),
            name: name.clone(),
            target: target.clone(),
            adapter: adapter.into(),
            settings: variant,
            build_mode: runtime.then(|| Mode::from_debug(self.debug)),
            sources: origins.clone(),
            tags: tags.clone(),
            dependencies: self.depends_on.clone(),
            artifact: artifact.clone(),
            origin: self.from_job.clone(),
            executor: Executor::Unavailable,
            blocked: None,
          };
          if !inputs.is_empty() && artifact.is_none() {
            task.blocked = Some("No corresponding artifact for this target".into());
          } else {
            match task.bind(root, db, self) {
              Ok(binding) => task.executor = binding,
              Err(e) => task.blocked = Some(e),
            }
          }
          tasks.push(task);
        }
      }
    }
    Ok(tasks)
  }
}
