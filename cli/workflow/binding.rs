//! Bind a validated selection to a compatible, trusted execution path.
use super::{
  error,
  plan::{Executor, Request, Settings, Task},
  registry::{strings, Catalog},
};
use crate::common::Query;
use serde_json::json;
use std::path::Path;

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
      if row["deployment"] != *deployment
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
      if s.compile_host.as_deref() == Some("local") {
        if self.kind != "programs"
          || !matches!(self.name.as_str(), "runtime" | "cli")
          || r.script.is_some()
        {
          return Err("Local builds require program runtime or cli".into());
        }
        if self.name == "cli" && adapter != "host" {
          return Err("CLI build requires native".into());
        }
        if !s.cores.is_empty()
          || !s.tokens_per_pass.is_empty()
          || s.backend.is_some()
          || s.precision.is_some()
          || s.context_capacity.is_some()
        {
          return Err("Program build does not accept model parameters".into());
        }
        let check =
          crate::build::program(root, &self.name, adapter, s.implementation.as_deref(), true)?;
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
          memory: 64,
          scratch: 4,
          package: 1,
        });
      }
      if adapter != "rk1828" || self.kind == "programs" {
        return Err("No registered exporter for this target".into());
      }
      let file = r
        .script
        .as_ref()
        .ok_or("Supply a trusted export script and space estimates")?;
      let script = std::fs::read_to_string(file).map_err(error)?;
      if script.trim().is_empty() {
        return Err("Empty exporter".into());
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
        ("programs", "cli") => Ok(Executor::CliVersion),
        _ => Err("No native benchmark adapter".into()),
      };
    }
    if adapter != "rk1828" || self.kind != "models" {
      return Err("No trusted device supervisor for this target and object".into());
    }
    if s.layers.is_some() || s.component.is_some() {
      return Err("Selected replay requires a dedicated supervisor".into());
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
      if matches("precision", &s.precision) && matches("backend", &s.backend) {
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
    if spec.model != self.name
      || meta["settings"]["backend"] != spec.backend
      || meta["settings"]["precision"] != spec.precision
    {
      return Err("Artifact and supervised profile mismatch".into());
    }
    let actual: Settings = serde_json::from_value(meta["settings"].clone()).map_err(error)?;
    if actual.context_capacity != Some(spec.capacity as u32)
      || !actual.targets.is_empty() && actual.targets != [self.target.clone()]
      || actual.compile_host.is_some()
      || actual.devices.iter().any(|d| d.is_empty())
      || actual
        .devices
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len()
        != actual.devices.len()
      || actual.component.is_some()
      || actual.layers.is_some()
      || actual.enable_profiling
      || actual.devices.is_empty()
      || actual.devices != s.devices && !s.devices.is_empty()
      || !s.tokens_per_pass.is_empty() && s.tokens_per_pass != actual.tokens_per_pass
      || !s.cores.is_empty() && s.cores != actual.cores
      || s.context_capacity.is_some() && s.context_capacity != actual.context_capacity
      || s.shape_mode.is_some() && s.shape_mode != actual.shape_mode
    {
      return Err("Supervised execution requires the exact full-model deployment".into());
    }
    let load = s.workload.clone().ok_or("Select --workload")?;
    let mode = s.mode.clone();
    *s = actual;
    s.mode = mode;
    s.workload = Some(load.clone());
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
    let files = strings(&meta["files"])?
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
    let mut signatures = vec![];
    for file in &files {
      if package.as_ref().is_some_and(|p| file.starts_with(p)) {
        signatures.push(None);
      } else if !file.is_file() {
        return Err(format!("Missing input {}", file.display()));
      } else {
        signatures.push(Some(signature(file)?));
      }
    }
    signatures.push(Some(signature(&supervisor)?));
    let input = &db.0["workloads"][&load];
    let path = root.join(
      input["requests"]
        .as_str()
        .ok_or("Missing workload request TSV")?,
    );
    let requests = std::fs::read_to_string(&path).map_err(error)?;
    let mode = s.mode.as_deref().unwrap_or("grouped");
    crate::bench::preview(&path, profile, mode)?;
    Ok(Executor::Schedule {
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
  let path = root.join(value).canonicalize().map_err(error)?;
  use std::os::unix::fs::PermissionsExt;
  if !path.is_file() || path.metadata().map_err(error)?.permissions().mode() & 0o111 == 0 {
    return Err("Expected an executable supervisor".into());
  }
  Ok(path)
}
