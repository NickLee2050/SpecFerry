//! Bind a validated selection to a compatible, trusted execution path.
use super::{
  error,
  plan::{Executor, Request, Settings, Task},
  registry::{strings, Catalog},
};
use crate::common::Query;
use serde_json::json;
use std::path::Path;

// A legacy hybrid catalog used the final stage as its backend label.
pub(super) fn mixed_profile(row: &serde_json::Value) -> bool {
  row["profile"]
    .as_str()
    .and_then(|profile| crate::bench::binding(profile).ok())
    .is_some_and(|spec| spec.backend == "mixed")
}

// The registered executable still validates ports and the supervisor verifies
// the deployed files. Refuse a bank that cannot run this pipeline at preview.
fn check_pipeline(manifest: &str) -> Query<()> {
  let mut lines = manifest.lines();
  if lines.next() != Some("specferry-qwen35-9b-c2048-w4a16-v1") || lines.next() != Some("1 64 128")
  {
    return Err("Expected Qwen3.5-9B W4 C2048 M1/M64/M128 bank".into());
  }
  let mut entries = std::collections::BTreeMap::new();
  for line in lines {
    let fields = line.split('\t').collect::<Vec<_>>();
    let [graph, card, core] = fields.as_slice() else {
      return Err("Invalid placement".into());
    };
    let card = card.parse::<usize>().map_err(error)?;
    let core = core.parse::<usize>().map_err(error)?;
    if card >= 4 || core >= 8 || entries.insert(*graph, (card, core)).is_some() {
      return Err(format!("Invalid or duplicate placement: {graph}"));
    }
  }
  for device in 0..4 {
    let mut take = |key: String| {
      entries
        .remove(key.as_str())
        .filter(|(d, _)| *d == device)
        .ok_or_else(|| format!("Missing {key} on device {device}"))
    };
    take(format!("m1/head{device}"))?;
    for width in [1, 64, 128] {
      for start in [device * 8, device * 8 + 4] {
        let mut owner = None;
        for layer in start..start + 3 {
          for part in ["projection", "output"] {
            let location = take(format!("m{width}/layer-{layer:02}/{part}"))?;
            if width == 64 && *owner.get_or_insert(location) != location {
              return Err(format!(
                "M64 shared buffers require one core for group at L{start}"
              ));
            }
          }
        }
        take(format!("m{width}/layer-{:02}/attention", start + 3))?;
      }
    }
  }
  if !entries.is_empty() {
    return Err("Unexpected Qwen bank entries".into());
  }
  Ok(())
}

fn signature(path: &Path) -> Query<super::plan::FileIdentity> {
  use std::os::unix::fs::MetadataExt;
  let m = path
    .metadata()
    .map_err(|e| format!("{}: {e}", path.display()))?;
  if !m.is_file() {
    return Err(format!("Expected a regular file: {}", path.display()));
  }
  Ok((m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec()))
}
impl Task {
  pub(crate) fn check_current(&self, root: &Path) -> Query<()> {
    let db = Catalog::load(root)?;
    db.check(&self.kind, &self.name, &self.target)?;
    if let Some(key) = &self.settings.workload {
      db.check("workloads", key, &self.target)?;
    }
    if db.0["targets"][&self.target]["adapter"] != self.adapter {
      return Err("Target adapter changed after submission".into());
    }
    if let Some(a) = &self.artifact {
      if self.origin.is_none()
        && (db.0["artifacts"][a].is_null() || db.0["artifacts"][a]["status"] == "retired")
      {
        return Err("Artifact unavailable".into());
      }
    }
    if let Executor::Schedule {
      supervisor,
      deployment,
      profile,
      requests,
      files,
      signatures,
      ..
    } = &self.executor
    {
      let key = self
        .artifact
        .as_deref()
        .ok_or("Missing artifact identity")?;
      let row = &db.0["artifacts"][key];
      // The submitted file list pins plan references even if the queue is opened elsewhere.
      let inputs = crate::bench::input_files(requests, deployment, root)?;
      if row["deployment"] != *deployment
        || !files.ends_with(&inputs)
        || row["profile"] != *profile
        || row["status"] == "retired"
        || trusted_supervisor(root, key)? != *supervisor
        || signatures.len() != files.len() + 1
        || files
          .iter()
          .chain([supervisor])
          .zip(signatures)
          .any(|(p, s)| s.as_ref().is_some_and(|v| signature(p).as_ref() != Ok(v)))
      {
        return Err("Deployment or supervisor changed after submission".into());
      }
    }
    Ok(())
  }

  pub(super) fn bind(&mut self, root: &Path, db: &Catalog, r: &Request) -> Query<Executor> {
    db.check(&self.kind, &self.name, &self.target)?;
    let mode = self.local_build_mode();
    let s = &mut self.settings;
    let target = &db.0["targets"][&self.target];
    let adapter = self.adapter.as_str();
    if let Some(b) = &s.backend {
      if !strings(&target["backends"])?.contains(b) {
        return Err(format!("Unsupported backend {b}"));
      }
    }
    if let Some(load) = &s.workload {
      db.check("workloads", load, &self.target)?;
    }
    if self.action == "compile" {
      let cross = s.compile_host.as_deref() == Some(crate::remote::HOST)
        && adapter == "rk1828"
        && self.kind == "programs"
        && self.name == "runtime";
      if cross || s.compile_host.as_deref() == Some("local") {
        if self.kind != "programs"
          || !matches!(self.name.as_str(), "runtime" | "device-checks")
          || r.script.is_some()
        {
          return Err("Builds require runtime or device-checks without a script".into());
        }
        if !s.cores.is_empty()
          || !s.tokens_per_pass.is_empty()
          || s.backend.is_some()
          || s.precision.is_some()
          || s.context_capacity.is_some()
        {
          return Err("Program build does not accept model parameters".into());
        }
        let check = crate::build::program(
          root,
          &self.name,
          adapter,
          s.implementation.as_deref(),
          mode,
          cross,
          true,
        )?;
        if !check.warnings.is_empty() {
          return Err(format!(
            "Missing prerequisites: {}",
            check.warnings.join(", ")
          ));
        }
        return Ok(Executor::Build);
      }
      if s.compile_host.as_deref() != Some(crate::remote::HOST) {
        return Err("Unauthorized compile host".into());
      }
      if self.kind == "programs"
        && self.name == "compiler-smoke"
        && adapter == "host"
        && r.script.is_none()
      {
        return Ok(Executor::Remote {
          script: include_str!("compiler-smoke.sh").into(),
          export: None,
          memory: 64,
          scratch: 4,
          package: 1,
        });
      }
      if adapter != "rk1828" || self.kind == "programs" {
        return Err("No registered exporter for this target".into());
      }
      let local = crate::config::settings(root)?;
      let worker = local
        .get("export")
        .ok_or("Configure [export] on the selected checkout")?;
      let get = |key: &str| -> Query<String> {
        let v = worker
          .get(key)
          .and_then(|v| v.as_str())
          .filter(|p| Path::new(p).is_absolute())
          .ok_or_else(|| format!("Missing export.{key}"))?;
        shlex::try_quote(v).map(|s| s.into_owned()).map_err(error)
      };
      let mut export = None;
      let script = if let Some(path) = &r.export_request {
        if *s
          != (Settings {
            targets: s.targets.clone(),
            compile_host: s.compile_host.clone(),
            ..Default::default()
          })
        {
          return Err("Specify all export options in --export-request only".into());
        }
        let tasks = crate::deploy::rk1828::remote_request(path, &self.name).map_err(error)?;
        export = Some(tasks.clone());
        let optional = |key: &str| {
          if worker.get(key).is_some() {
            get(key)
          } else {
            Ok("''".to_string())
          }
        };
        let compiler_path = optional("compiler_bin")?;
        format!(
          r#"workspace={}
compiler_path={compiler_path}
if [[ -n "$compiler_path" ]]; then export PATH="$compiler_path:$PATH"; fi
export SPECFERRY_QWEN4_SOURCE={}
export SPECFERRY_EXPORT_PYTHON={} SPECFERRY_EXPORT_TOOLKIT={} SPECFERRY_EXPORT_DEPS={}
export PATH="$(dirname "$SPECFERRY_EXPORT_PYTHON"):$PATH"
mkdir package
"$workspace/build/specferry" --location "$workspace" manage artifacts rk1828 --json <<'SF_TASKS'
{tasks}
SF_TASKS
(
  cd package
  find . -type f -printf '%s\t%P\n' | LC_ALL=C sort > ../inventory
  test -s ../inventory
  mv -T ../inventory payload.tsv
)"#,
          get("workspace")?,
          optional("qwen4_source")?,
          get("interpreter")?,
          get("toolkit")?,
          optional("dependencies")?
        )
      } else {
        let file = r
          .script
          .as_ref()
          .ok_or("Supply an export request or trusted script and budgets")?;
        let script = std::fs::read_to_string(file).map_err(error)?;
        if script.trim().is_empty() {
          return Err("Empty exporter".into());
        }
        script
      };
      let conf = shlex::try_quote(&json!({"name":self.name,"settings":s}).to_string())
        .map_err(error)?
        .into_owned();
      let check = include_str!("../../tools/deploy/export/rk1828/check_toolchain.sh");
      let script = format!(
        "export HOME=\"$PWD/home\" TMPDIR=\"$PWD/tmp\"\n\
        mkdir -p \"$HOME\" \"$TMPDIR\"\nexport LD_LIBRARY_PATH={}\n\
        bash -s -- {} {} <<'SF_TOOL_CHECK'\n{check}\nSF_TOOL_CHECK\n\
        export SPECFERRY_REQUEST={conf}\n{script}",
        get("libraries")?,
        get("toolkit")?,
        get("verified_home")?
      );
      return Ok(Executor::Remote {
        script,
        export,
        scratch: r.scratch_mib.unwrap().get(),
        memory: r.memory_mib.unwrap().get(),
        package: r.package_mib.unwrap().get(),
      });
    }
    if s.enable_profiling {
      return Err("No registered profiling adapter for this execution".into());
    }
    if adapter == "host"
      && *s
        == (Settings {
          targets: vec![self.target.clone()],
          ..Default::default()
        })
    {
      if self.artifact.is_some() && self.origin.is_none() {
        return Err("Native controls require a supported build job or no artifact".into());
      }
      return match (self.kind.as_str(), self.name.as_str()) {
        ("operators", "gemm") => Ok(Executor::NativeGemm),
        ("programs", "cli") if self.origin.is_none() => Ok(Executor::CliVersion),
        _ => Err("No native benchmark adapter".into()),
      };
    }
    if adapter != "rk1828" || self.kind != "models" {
      return Err("No trusted device supervisor for this target and object".into());
    }
    let mut artifacts = vec![];
    for (key, meta) in db.entries("artifacts")? {
      if self.artifact.as_ref().is_some_and(|id| id != key)
        || meta["name"] != self.name
        || meta["target"] != self.target
        || meta["status"] == "retired"
      {
        continue;
      }
      let matches = |key: &str, expected: &Option<String>| {
        expected
          .as_ref()
          .is_none_or(|v| meta["settings"][key] == *v)
      };
      if matches("precision", &s.precision)
        && matches("backend", &s.backend)
        && s
          .context_capacity
          .is_none_or(|c| meta["settings"]["context-capacity"] == c)
        && matches("layers", &s.layers)
        && matches("component", &s.component)
        && (self.artifact.is_some()
          || s.component.is_some()
          || meta["settings"]["component"].is_null())
      {
        artifacts.push((key, meta))
      }
    }
    if artifacts.len() != 1 {
      let ids = artifacts.iter().map(|(k, _)| *k).collect::<Vec<_>>();
      return Err(format!(
        "Select one registered deployment with --artifact. Candidates: {ids:?}"
      ));
    }
    let (id, meta) = artifacts[0];
    let profile = meta["profile"]
      .as_str()
      .ok_or("Missing supervised profile")?;
    let spec = crate::bench::binding(profile)?;
    let legacy_mixed = spec.backend == "mixed" && meta["settings"]["backend"] == "llm-session";
    if legacy_mixed && s.backend.is_some() && self.artifact.is_none() {
      return Err("Hybrid deployment cannot be selected as pure Session".into());
    }
    if spec.model != self.name
      || (!legacy_mixed && meta["settings"]["backend"] != spec.backend)
      || meta["settings"]["precision"] != spec.precision
    {
      return Err("Artifact and supervised profile mismatch".into());
    }
    let mut actual: Settings = serde_json::from_value(meta["settings"].clone()).map_err(error)?;
    actual.backend = Some(spec.backend.into());
    if profile == "qwen4-w8-dialogue"
      && (actual.devices.len() != 4 || actual.tokens_per_pass != [1])
    {
      return Err("Native Qwen4 dialogue requires four devices and M1".into());
    }
    if profile == "qwen35-9b-w4-c2048"
      && (actual.devices.len() != 4 || actual.tokens_per_pass != [128])
    {
      return Err("Qwen3.5-9B W4 C2048 requires four devices and M128".into());
    }
    if profile == "qwen35-9b-w4-c2048-m64"
      && (actual.devices.len() != 4 || actual.tokens_per_pass != [64])
    {
      return Err("Qwen3.5-9B W4 C2048 pipeline requires four devices and M64".into());
    }
    if spec.replay {
      if actual.layers.as_deref() != Some("0")
        || actual.component.as_deref() != Some("shared-expert")
        || actual.context_capacity.is_some()
        || actual.devices.len() != 1
        || !actual.cores.is_empty()
        || !actual.tokens_per_pass.is_empty()
      {
        return Err(
          "Expected one card, L0 shared-expert and a case table for rows and cores".into(),
        );
      }
    } else if actual.context_capacity != Some(spec.capacity as u32)
      || actual.component.is_some()
      || actual.layers.is_some()
      || (spec.independent && actual.devices.len() != 4)
    {
      return Err("Expected a full-model deployment with matching context and devices".into());
    }
    if s.component.is_some() && s.component != actual.component
      || s.layers.is_some() && s.layers != actual.layers
      || !actual.targets.is_empty() && actual.targets != [self.target.clone()]
      || actual.compile_host.is_some()
      || actual.devices.iter().any(|d| d.is_empty())
      || actual
        .devices
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len()
        != actual.devices.len()
      || actual.enable_profiling
      || actual.devices.is_empty()
      || actual.devices != s.devices && !s.devices.is_empty()
      || !s.tokens_per_pass.is_empty() && s.tokens_per_pass != actual.tokens_per_pass
      || !s.cores.is_empty() && s.cores != actual.cores
      || s.context_capacity.is_some() && s.context_capacity != actual.context_capacity
      || s.shape_mode.is_some() && s.shape_mode != actual.shape_mode
    {
      return Err("Supervised execution requires the exact registered deployment".into());
    }
    actual.workload = s.workload.take();
    let mode = s
      .mode
      .clone()
      .or_else(|| spec.independent.then(|| "independent".to_owned()));
    *s = actual;
    s.mode = mode;
    s.targets = vec![self.target.clone()];
    self.artifact = Some(id.into());
    let get = |k: &str| {
      meta[k]
        .as_str()
        .filter(|x| !x.is_empty())
        .ok_or_else(|| format!("Missing {id}.{k}"))
    };
    let supervisor = trusted_supervisor(root, id)?;
    let deployment = get("deployment")?.to_string();
    let package = if self.origin.is_some() {
      let relative = Path::new(get("package")?);
      if !relative.starts_with(".cache/deploy")
        || relative.components().count() < 3
        || !relative
          .components()
          .all(|c| matches!(c, std::path::Component::Normal(_)))
      {
        return Err("Bind the producer to a fresh path under .cache/deploy".into());
      }
      Some(root.join(relative))
    } else {
      None
    };
    let mut files = strings(&meta["files"])?
      .iter()
      .map(|p| {
        if Path::new(p)
          .components()
          .any(|c| matches!(c, std::path::Component::ParentDir))
        {
          return Err("Deployment manifest paths cannot use ..");
        }
        Ok(root.join(p))
      })
      .collect::<Result<Vec<_>, _>>()?;
    if let Some(p) = &package {
      if !files.iter().any(|f| f.starts_with(p)) {
        return Err("Manifest must include the produced package".into());
      }
      if p.try_exists().map_err(error)? {
        return Err("Expected a fresh deployment path".into());
      }
    }
    if files.is_empty() {
      return Err("Missing deployment input manifest".into());
    }
    let check_file = |file: &std::path::PathBuf| {
      if package.as_ref().is_some_and(|p| file.starts_with(p)) {
        Ok(None)
      } else if !file.is_file() {
        Err(format!("Missing input {}", file.display()))
      } else {
        signature(file).map(Some)
      }
    };
    let mut signatures = files.iter().map(check_file).collect::<Query<Vec<_>>>()?;
    if profile == "qwen35-9b-w4-c2048-m64" {
      let bank = files
        .iter()
        .filter(|path| path.ends_with("rows.tsv"))
        .collect::<Vec<_>>();
      let [path] = bank.as_slice() else {
        return Err("Register exactly one Qwen bank rows.tsv".into());
      };
      check_pipeline(&std::fs::read_to_string(path).map_err(error)?)?;
      let layout = path.with_file_name("attention.tsv");
      if !files.contains(&layout)
        || std::fs::read_to_string(&layout).map_err(error)?.trim() != "repeat-current-kv-v1"
      {
        return Err("Register attention.tsv with the repeat-current-kv-v1 layout".into());
      }
    }
    let load = s.workload.as_deref().ok_or("Select --workload")?;
    let input = &db.0["workloads"][load];
    let path = root.join(
      input["requests"]
        .as_str()
        .ok_or("Missing workload request table")?,
    );
    let requests =
      std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    for file in crate::bench::input_files(&requests, &deployment, root)? {
      signatures.push(check_file(&file)?);
      files.push(file);
    }
    signatures.push(Some(signature(&supervisor)?));
    let mode = s.mode.as_deref().unwrap_or("grouped");
    let preview = crate::bench::preview(root, &requests, profile, mode)?.summary;
    Ok(Executor::Schedule {
      preview: Some(preview),
      profile: profile.to_owned(),
      supervisor,
      requests,
      deployment,
      files,
      signatures,
      package,
    })
  }
}

fn trusted_supervisor(root: &Path, id: &str) -> Query<std::path::PathBuf> {
  let local = crate::config::settings(root)?;
  let value = local
    .get("supervisors")
    .and_then(|v| v.get(id))
    .and_then(|s| s.as_str())
    .ok_or_else(|| format!("Register {id} in local.toml [supervisors]"))?;
  let path = root
    .join(value)
    .canonicalize()
    .map_err(|e| format!("Supervisor {value}: {e}"))?;
  use std::os::unix::fs::PermissionsExt;
  if !path.is_file() || path.metadata().map_err(error)?.permissions().mode() & 0o111 == 0 {
    return Err("Expected an executable supervisor".into());
  }
  Ok(path)
}
