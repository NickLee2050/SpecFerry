use super::{environment::Environment, error, identifier, registry::Catalog, requests::Workloads};
use crate::{
  common::{Query, Report},
  scheduler::{self, Jobs, Queues},
};
use clap::{Args, Subcommand};
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum Manage {
  /// Initialize, inspect and check build hosts, targets and runtime devices.
  Env(Environment),
  /// Show definitions or change local model availability without deleting data.
  Models {
    #[command(flatten)]
    selection: Selection,
    /// Retire on selected targets or everywhere if no target is given.
    #[arg(long, requires = "name", conflicts_with = "restore")]
    retire: bool,
    /// Remove a local retirement. Project exclusions still apply.
    #[arg(long, requires = "name")]
    restore: bool,
    #[arg(long)]
    dry_run: bool,
  },
  /// List, fetch, stage or verify a package without opening devices.
  Artifacts(Artifacts),
  /// Show registered workloads or check a batch of token IDs before starting a device.
  Workloads(Workloads),
  /// Inspect, pause or resume queues and dispatch eligible work.
  Queues(Queues),
  /// Inspect job evidence or change pending order.
  Jobs(Jobs),
  /// Publish a portable experiment report without changing a queue or its release markers.
  Reports(super::reports::Reports),
  /// Inspect workspace layout, run tests or format sources.
  #[command(group(
    clap::ArgGroup::new("workspace_action").args(["test", "check_format", "format", "publish_cli"])
  ))]
  Workspace {
    #[arg(long = "of-job", visible_alias = "job")]
    job: Option<String>,
    /// Publish this checkout's freshly linked Release CLI as build/specferry.
    #[arg(long, conflicts_with = "job")]
    publish_cli: bool,
    /// Run offline workspace tests. Defaults to Release on the local CPU.
    #[arg(long, conflicts_with = "job")]
    test: bool,
    /// Run tests in Debug mode.
    #[arg(long, requires = "test")]
    debug: bool,
    /// Run native Rust tests whose names contain this string. Fail if no test runs.
    #[arg(long, requires = "test")]
    filter: Option<String>,
    /// Check Rust, C++, Python and source width without modifying sources.
    #[arg(long, conflicts_with_all = ["job", "test"])]
    check_format: bool,
    /// Format selected source files or directories relative to the repository.
    #[arg(long, num_args = 1.., value_name = "PATH", conflicts_with = "job")]
    format: Vec<PathBuf>,
    /// Check selected sources without writing changes.
    #[arg(long, requires = "format")]
    check: bool,
    #[arg(long, requires = "test")]
    target: Option<String>,
    #[arg(long, requires = "workspace_action")]
    dry_run: bool,
  },
}

#[derive(Args)]
pub struct Selection {
  #[arg(long)]
  pub name: Option<String>,
  #[arg(long = "target", value_delimiter = ',')]
  pub targets: Vec<String>,
}

#[derive(Args)]
pub struct Artifacts {
  #[command(subcommand)]
  package: Option<crate::deploy::Package>,
  #[command(flatten)]
  selection: Selection,
  #[arg(long = "of-model", visible_alias = "model")]
  model: Option<String>,
  /// Inspect registered deployments and their offline benchmark prerequisites.
  #[arg(long)]
  deployed: bool,
  /// Check deployed artifacts against a registered workload without submitting jobs.
  #[arg(
    long = "with-workload",
    visible_alias = "workload",
    requires = "deployed"
  )]
  workload: Option<String>,
  /// Verified remote package to retrieve.
  #[arg(long,requires="output",conflicts_with_all=["verify","stage"])]
  fetch: Option<String>,
  /// Retrieve the successful remote compile attempt by job name or ID.
  #[arg(long,requires="output",conflicts_with_all=["verify","stage","fetch"])]
  fetch_job: Option<String>,
  #[arg(long, requires = "output", conflicts_with = "verify")]
  stage: Option<PathBuf>,
  #[arg(long, conflicts_with = "output")]
  verify: Option<PathBuf>,
  #[arg(long)]
  output: Option<PathBuf>,
}

impl Manage {
  pub fn run(&self, root: &Path, opts: &crate::common::Options) -> Query<Report> {
    match self {
      Self::Env(e) => e.run(root),
      Self::Queues(q) => q.run(root),
      Self::Jobs(j) => j.run(root, opts),
      Self::Reports(reports) => reports.run(),
      Self::Workspace {
        publish_cli: true,
        dry_run,
        ..
      } => crate::build::publish_cli(root, *dry_run),
      Self::Workspace {
        check_format,
        format,
        check,
        dry_run,
        ..
      } if *check_format || !format.is_empty() => {
        crate::build::format(root, format, *check_format || *check, *dry_run)
      }
      Self::Workspace {
        test: true,
        debug,
        target,
        filter,
        dry_run,
        ..
      } => {
        let config = super::local_target(root, target.as_slice(), vec![])?;
        crate::build::test(
          root,
          &config,
          crate::config::Mode::from_debug(*debug),
          *dry_run,
          filter.as_deref(),
        )
      }
      Self::Workspace { job: None, .. } => crate::config::inspect(root),
      Self::Workspace { job: Some(id), .. } => {
        let dir = scheduler::results(root, id)?;
        let mut r = Report::new(&["file", "bytes", "directory"]);
        for file in std::fs::read_dir(&dir).map_err(error)? {
          let file = file.map_err(error)?;
          let ty = file.file_type().map_err(error)?;
          if ty.is_symlink() {
            continue;
          }
          r.rows.push(
            json!({"file":file.file_name().to_string_lossy(),"directory":ty.is_dir(),
            "bytes":if ty.is_file(){Some(file.metadata().map_err(error)?.len())}else{None}}),
          )
        }
        r.summary = json!({"location":dir,"recursive":false});
        Ok(r)
      }
      Self::Models {
        selection,
        retire,
        restore,
        dry_run,
      } => {
        let db = Catalog::load(root)?;
        let targets = db.targets(&selection.targets)?;
        if *retire || *restore {
          return db.lifecycle(root, selection.name.as_deref(), &targets, *retire, *dry_run);
        }
        db.list("models", selection.name.as_deref(), &targets)
      }
      Self::Workloads(s) => s.run(root),
      Self::Artifacts(a) => a.run(root),
    }
  }
}

impl Artifacts {
  pub(crate) fn is_listing(&self) -> bool {
    self.output.is_none() && self.verify.is_none() && self.package.is_none()
  }

  fn run(&self, root: &Path) -> Query<Report> {
    if !self.is_listing() {
      if self.deployed
        || self.selection.name.is_some()
        || !self.selection.targets.is_empty()
        || self.model.is_some()
      {
        return Err("Do not combine package actions with listing filters".into());
      }
      if let Some(p) = &self.package {
        if self.output.is_some() || self.verify.is_some() {
          return Err("Choose one package action".into());
        }
        return p.run().map_err(error);
      }
      if let Some(p) = &self.verify {
        return crate::deploy::verify(p).map_err(error);
      }
      let out = self.output.as_deref().ok_or("Missing output")?;
      if let Some(job) = &self.fetch_job {
        let key = scheduler::published_package(root, job)?;
        let mut report = crate::remote::fetch(root, &key, out)?;
        report.summary["job"] = json!(job);
        report.summary["package"] = json!(key);
        return Ok(report);
      }
      if let Some(key) = &self.fetch {
        identifier(key)?;
        return crate::remote::fetch(root, key, out);
      }
      let p = self.stage.as_deref().ok_or("Choose --stage or --fetch")?;
      return crate::deploy::stage(p, out).map_err(error);
    }
    let db = Catalog::load(root)?;
    let targets = db.targets(&self.selection.targets)?;
    let workload = self
      .workload
      .as_deref()
      .map(|name| db.resolve("workloads", name))
      .transpose()?;
    let artifact = match &self.selection.name {
      Some(s) => Some(db.lookup("artifacts", s)?.unwrap_or_else(|| s.clone())),
      None => None,
    };
    let mut r = Report::new(&[
      "artifact",
      "name",
      "target",
      "backend",
      "precision",
      "profile",
      "deployment",
    ]);
    let model = self
      .model
      .as_deref()
      .map(|m| db.resolve("models", m))
      .transpose()?;
    for (id, row) in db.entries("artifacts")? {
      if artifact.as_ref().is_some_and(|s| s != id)
        || model.as_ref().is_some_and(|m| row["name"] != *m)
        || !targets.is_empty() && !targets.iter().any(|t| row["target"] == *t)
        || self.deployed && row["deployment"].as_str().is_none_or(str::is_empty)
      {
        continue;
      }
      let mut item = json!({"artifact":id,"name":row["name"],"target":row["target"],
        "backend":row["settings"]["backend"],"precision":row["settings"]["precision"],
        "profile":row["profile"],"deployment":row["deployment"]});
      if super::binding::mixed_profile(row) {
        item["backend"] = json!("mixed");
      }
      if self.deployed {
        deployment_details(root, &db, id, workload.as_deref(), &mut item);
      }
      r.rows.push(item);
    }
    if self.deployed {
      r.extend_columns(&["state", "reason"]);
      r.optional_fields(&[
        "context_capacity",
        "tokens_per_pass",
        "devices",
        "workload",
        "loads",
        "requests",
      ]);
      r.details = &[
        &["artifact", "name", "target", "backend", "precision"],
        &[
          "profile",
          "deployment",
          "context_capacity",
          "tokens_per_pass",
        ],
        &["devices"],
        &["workload", "loads", "requests", "state", "reason"],
      ];
      let eligible = r.rows.iter().filter(|v| v["state"] == "eligible").count();
      r.summary = json!({"source":"catalog","preview":true,"verified_now":false,
        "workload":workload,"eligible":eligible,"blocked":r.rows.len()-eligible});
      return Ok(r);
    }
    r.optional_fields(&["source"]);
    for job in scheduler::records(root)? {
      if job["action"] != "compile"
        || job["state"] != "done"
        || artifact.as_ref().is_some_and(|s| job["job"] != *s)
        || model.as_ref().is_some_and(|m| job["name"] != *m)
        || !targets.is_empty() && !targets.iter().any(|t| job["target"] == *t)
        || r.rows.iter().any(|v| v["artifact"] == job["job"])
      {
        continue;
      }
      r.rows.push(
        json!({"artifact":job["job"],"name":job["name"],"target":job["target"],
        "backend":job["backend"],"precision":job["precision"],"deployment":"build only",
        "source":job["location"]}),
      );
    }
    r.summary = json!({"source":"catalog and completed builds","verified_now":false});
    Ok(r)
  }
}

fn deployment_details(
  root: &Path,
  db: &Catalog,
  id: &str,
  workload: Option<&str>,
  item: &mut serde_json::Value,
) {
  use super::plan::{Executor, Request};
  let settings = &db.0["artifacts"][id]["settings"];
  item["context_capacity"] = settings["context-capacity"].clone();
  item["tokens_per_pass"] = settings["tokens-per-pass"].clone();
  item["devices"] = settings["devices"].clone();
  item["workload"] = json!(workload);
  let reason = match Request::preview_deployment(root, db, id, workload) {
    Err(e) => Some(e),
    Ok(task) => {
      item["workload"] = json!(task.settings.workload);
      if let Executor::Schedule {
        preview: Some(plan),
        ..
      } = task.executor
      {
        item["loads"] = plan["planned_groups"].clone();
        item["requests"] = plan["scheduled_requests"].clone();
      }
      task.blocked
    }
  };
  item["state"] = json!(if reason.is_some() {
    "blocked"
  } else {
    "eligible"
  });
  item["reason"] = json!(reason.unwrap_or_default());
}
