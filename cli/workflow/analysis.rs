use super::{error, history, manage::Selection, registry::Catalog};
use crate::{
  common::{Query, Report},
  scheduler,
};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::{
  fs,
  path::{Path, PathBuf},
};

#[derive(Subcommand)]
pub enum Analyze {
  /// Inspect model structure and lifecycle.
  Model(Selection),
  /// Inspect registered operators.
  Operator(Selection),
  /// Inspect per-core static memory estimates in a build evidence directory.
  Compilation(Source),
  /// Read historic measurements, replay timings or compare matched requests.
  Performance(Metrics),
  /// Inspect recorded token IDs, accuracy or compare two raw tensors.
  Output(Output),
  /// Summarize measured coverage by model, backend and precision.
  Coverage(Metrics),
  /// Browse archived sources and recorded task names.
  Runs(crate::catalog::Experiments),
  /// Summarize coverage and recorded recovery constraints.
  Context,
  #[command(flatten)]
  Study(crate::bench::Study),
}
#[derive(Args)]
pub struct Source {
  #[arg(long = "of-job", visible_alias = "job")]
  job: Option<String>,
  /// Artifact with an evidence directory or a completed compile job name.
  #[arg(
    long = "of-artifact",
    visible_alias = "artifact",
    conflicts_with = "job"
  )]
  artifact: Option<String>,
}
impl Source {
  fn resolve(&self, base: &Path, action: &str) -> Query<PathBuf> {
    if let Some(key) = &self.job {
      return scheduler::evidence(base, key, Some(action));
    }
    if let Some(key) = &self.artifact {
      let db = Catalog::load(base)?;
      if let Some(name) = db.lookup("artifacts", key)? {
        let location = db.0["artifacts"][name]["evidence"]
          .as_str()
          .ok_or("No evidence directory registered for this artifact")?;
        let dir = base.join(location).canonicalize().map_err(error)?;
        if !dir.starts_with(base) || !dir.is_dir() {
          return Err("Expected an evidence directory within the selected checkout".into());
        }
        return Ok(dir);
      }
      if action != "compile" {
        return Err("Select a registered artifact with execution evidence or use --job".into());
      }
      return scheduler::evidence(base, key, Some(action));
    }
    Ok(base.into())
  }
}
#[derive(Args)]
pub struct Metrics {
  #[command(flatten)]
  source: Source,
  #[arg(long = "of-model", visible_alias = "model")]
  model: Option<String>,
  /// Filter tagged jobs by operator.
  #[arg(long="of-operator",visible_alias="operator",requires="tag",
    conflicts_with_all=["model","program","job","artifact"])]
  operator: Option<String>,
  /// Filter tagged jobs by program.
  #[arg(long="of-program",visible_alias="program",requires="tag",
    conflicts_with_all=["model","job","artifact"])]
  program: Option<String>,
  #[arg(long = "target", value_delimiter = ',')]
  targets: Vec<String>,
  #[arg(long = "with-backend", visible_alias = "backend")]
  backend: Option<String>,
  #[arg(long = "with-precision", visible_alias = "precision")]
  precision: Option<String>,
  #[arg(long)]
  input: Option<u64>,
  /// Compare with a second file under --view compare.
  #[arg(long, requires = "location")]
  candidate: Option<PathBuf>,
  /// Break down coverage by execution path.
  #[arg(long)]
  features: bool,
  /// Select a recorded request tag or a set of workflow jobs.
  #[arg(long)]
  tag: Option<String>,
  #[arg(long,value_parser=["summary","breakdown","compare"],default_value="summary")]
  view: String,
  #[arg(long,value_parser=["markdown","table"],default_value="table")]
  format: String,
}

#[derive(Args)]
pub struct Output {
  #[command(flatten)]
  source: Source,
  #[arg(long,value_parser=["tokens","error","numerics"])]
  view: Option<String>,
  #[arg(long,requires_all=["actual","dtype"])]
  reference: Option<PathBuf>,
  #[arg(long, requires = "reference")]
  actual: Option<PathBuf>,
  #[arg(long, requires = "reference")]
  dtype: Option<crate::validate::Dtype>,
  /// Require exactly this many values in each tensor.
  #[arg(long, requires = "reference")]
  elements: Option<u64>,
  #[arg(long, requires = "reference", conflicts_with = "bitwise")]
  atol: Option<f64>,
  #[arg(long, requires = "reference", conflicts_with = "bitwise")]
  rtol: Option<f64>,
  #[arg(long, requires = "reference")]
  bitwise: bool,
  /// Fail on unequal values. Explicit bitwise or tolerance checks also enforce this.
  #[arg(long, requires = "reference")]
  check: bool,
}

fn evidence(root: &Path) -> PathBuf {
  if root.join("evidence").is_dir() {
    root.join("evidence")
  } else {
    root.into()
  }
}
fn read(path: &Path) -> Query<Value> {
  serde_json::from_reader(fs::File::open(path).map_err(error)?).map_err(error)
}
fn supervised(root: &Path, output: bool) -> Query<Report> {
  let dir = if root.join("supervised").is_dir() {
    root.join("supervised")
  } else {
    root.into()
  };
  let jobs = fs::read_to_string(dir.join("control/jobs")).map_err(error)?;
  let mut report = if output {
    Report::new(&["job", "tag", "result"])
  } else {
    Report::new(&[
      "job",
      "tag",
      "arm",
      "input",
      "output",
      "setup_s",
      "reset_s",
      "ttft_s",
      "post_first_tok_s",
      "wall_s",
    ])
  };
  for line in jobs.lines() {
    let id = line.split_whitespace().next().ok_or("Invalid job name")?;
    super::identifier(id)?;
    let p = dir.join("results").join(id).join("accepted.json");
    if !p.try_exists().map_err(error)? {
      report.warnings.push(format!("No accepted data: {id}"));
      continue;
    }
    let data = read(&p)?;
    for row in data["requests"].as_array().ok_or("Missing requests")? {
      let mut row = row.clone();
      row["job"] = json!(id);
      row["arm"] = data["arm"].clone();
      report.rows.push(row)
    }
  }
  report.summary =
    json!({"scope":"accepted requests","drained":dir.join("evidence/drained").is_file()});
  Ok(report)
}
impl Analyze {
  pub fn markdown(&self) -> bool {
    matches!(self,Self::Performance(m)|Self::Coverage(m) if m.format=="markdown")
  }
  pub fn validate_arguments(&self) -> Query<()> {
    if let Self::Performance(m) | Self::Coverage(m) = self {
      if m.features && !matches!(self, Self::Coverage(_)) {
        return Err("--features requires analyze coverage".into());
      }
      if m.view == "compare" {
        m.comparison(m.model.clone()).axis()?;
      } else if m.candidate.is_some() {
        return Err("--candidate requires --view compare".into());
      }
    }
    Ok(())
  }
  pub fn run(&self, root: &Path) -> Query<Report> {
    match self {
      Self::Runs(a) => crate::catalog::experiments(root, a),
      Self::Context => crate::catalog::context(root),
      Self::Study(s) => s.run(root),
      Self::Model(s) | Self::Operator(s) => {
        let db = Catalog::load(root)?;
        db.list(
          if matches!(self, Self::Model(_)) {
            "models"
          } else {
            "operators"
          },
          s.name.as_deref(),
          &db.targets(&s.targets)?,
        )
      }
      Self::Compilation(src) => {
        let dir = src.resolve(root, "compile")?;
        if dir.join("report.json").is_file() {
          let record = read(&dir.join("report.json"))?;
          let mut r = Report::new(&["command", "output"]);
          r.summary = record["summary"].clone();
          r.rows = record["rows"]
            .as_array()
            .ok_or("Missing command evidence")?
            .clone();
          Ok(r)
        } else {
          history::compilation(&evidence(&dir))
        }
      }
      Self::Output(a) => {
        let path = a.source.resolve(root, "bench")?;
        if let Some(reference) = &a.reference {
          if a.source.job.is_some()
            || a.source.artifact.is_some()
            || a.view.as_deref() == Some("tokens")
          {
            return Err("Raw tensor comparisons require explicit paths only".into());
          }
          let mut report = crate::validate::Validate {
            expected: reference.clone(),
            actual: a.actual.clone().ok_or("Missing --actual")?,
            dtype: a.dtype.ok_or("Missing --dtype")?,
            elements: a.elements,
            atol: a.atol.unwrap_or_default(),
            rtol: a.rtol.unwrap_or_default(),
            bitwise: a.bitwise,
          }
          .run()
          .map_err(error)?;
          if !a.check
            && !a.bitwise
            && a.atol.is_none()
            && a.rtol.is_none()
            && report.summary["passed"] == false
          {
            report.warnings.append(&mut report.errors);
            report.summary["diagnostic"] = json!(true);
          }
          return Ok(report);
        }
        let dir = evidence(&path);
        if dir.join("accuracy").is_file() && a.view.as_deref() != Some("tokens") {
          return history::accuracy(&dir);
        }
        if matches!(a.view.as_deref(), Some("error" | "numerics")) {
          return Err("No recorded reference. Supply --reference, --actual and --dtype".into());
        }
        supervised(&path, true)
      }
      Self::Performance(m) | Self::Coverage(m) => m.run(root, matches!(self, Self::Coverage(_))),
    }
  }
}
impl Metrics {
  fn comparison(&self, model: Option<String>) -> crate::experiments::Comparison {
    crate::experiments::Comparison {
      filters: crate::experiments::Filters {
        model,
        backend: self
          .backend
          .as_ref()
          .map(|s| s.replace("llm-session", "Session")),
        precision: self.precision.clone(),
        input: self.input,
      },
      candidate: self.candidate.clone(),
    }
  }
  fn run(&self, root: &Path, coverage: bool) -> Query<Report> {
    let path = self.source.resolve(root, "bench")?;
    let dir = evidence(&path);
    let db = Catalog::load(root)?;
    let targets = db.targets(&self.targets)?;
    let model = self
      .model
      .as_ref()
      .map(|m| db.resolve("models", m))
      .transpose()?;
    if self.tag.is_some()
      && self.source.job.is_none()
      && self.source.artifact.is_none()
      && crate::common::repository(root)
    {
      if coverage || self.view == "compare" {
        return Err("Use a performance summary or breakdown for tagged jobs".into());
      }
      let object = if let Some(key) = &self.operator {
        Some(("operators", db.resolve("operators", key)?))
      } else if let Some(key) = &self.program {
        Some(("programs", db.resolve("programs", key)?))
      } else {
        model.map(|v| ("models", v))
      };
      return self.tagged(root, &targets, object);
    }
    if self.operator.is_some() || self.program.is_some() {
      return Err("Select a tagged set of workflow jobs in a checkout".into());
    }
    let compare = self.view == "compare";
    if coverage && self.view != "summary" {
      return Err("Use analyze performance for timing views".into());
    }
    let replay = dir.join("plan").is_file();
    let scheduled = path.join("supervised").is_dir() || path.join("control/jobs").is_file();
    let native = path.join("report.json").is_file() && !scheduled;
    if (scheduled || replay || native)
      && (model.is_some()
        || self.backend.is_some()
        || self.precision.is_some()
        || self.input.is_some()
        || compare
        || coverage)
    {
      return Err("This source is a single execution. Use a ledger for cross-run filters".into());
    }
    let mut r = if !coverage && !compare && dir.join("plan").is_file() {
      history::performance(&dir)?
    } else if !coverage
      && !compare
      && (path.join("supervised").is_dir() || path.join("control/jobs").is_file())
    {
      supervised(&path, false)?
    } else if path.join("report.json").is_file() && !coverage && !compare {
      let data = read(&path.join("report.json"))?;
      let mut r = Report::new(&["job", "wall_s", "scope"]);
      r.summary = data["summary"].clone();
      r
    } else {
      let c = self.comparison(model);
      if coverage {
        crate::experiments::coverage(
          &path,
          &crate::experiments::Coverage {
            filters: c.filters,
            features: self.features,
          },
        )?
      } else if compare {
        crate::experiments::compare(&path, &c)?
      } else {
        crate::experiments::results(&path, &c.filters)?
      }
    };
    if !targets.is_empty() {
      if native && !targets.iter().any(|s| s == "native") {
        return Err("The selected record is a native control".into());
      }
      for row in &mut r.rows {
        let backend = row["backend"]
          .as_str()
          .or_else(|| row["base_backend"].as_str())
          .or_else(|| row["new_backend"].as_str());
        row["target"] = json!(match backend {
          Some("soc") => "np101-soc",
          Some("ep") => "np101-ep",
          _ if row["platform"] == "np101" => "unknown",
          _ if native => "native",
          _ => "rk1828",
        });
      }
      r.rows
        .retain(|row| targets.iter().any(|s| row["target"] == *s));
      if r.rows.is_empty() && !native {
        r.summary = json!({"matched":0})
      }
      for t in &targets {
        if !r.rows.iter().any(|v| v["target"] == *t) && !native {
          r.warnings
            .push(format!("No matching records for {t} at this location"))
        }
      }
    }
    if let Some(tag) = &self.tag {
      if !scheduled {
        return Err("Request tags require supervised measurements".into());
      }
      r.rows.retain(|v| v["tag"] == *tag)
    }
    if self.view == "breakdown" && !scheduled && !replay && !native {
      let mut phases = Report::new(&[
        "model",
        "backend",
        "decoder",
        "input",
        "output",
        "ttft_s",
        "after_first_s",
        "wall_s",
        "scope",
      ]);
      for row in &mut r.rows {
        if let (Some(wall), Some(first)) = (row["wall_s"].as_f64(), row["ttft_s"].as_f64()) {
          if wall >= first {
            row["after_first_s"] = json!(wall - first)
          }
        }
      }
      phases.rows = r.rows;
      phases.summary = r.summary;
      phases.warnings = r.warnings;
      phases.errors = r.errors;
      return Ok(phases);
    }
    Ok(r)
  }

  fn tagged(
    &self,
    root: &Path,
    targets: &[String],
    object: Option<(&str, String)>,
  ) -> Query<Report> {
    let mut r = Report::new(&[
      "job",
      "target",
      "object",
      "backend",
      "precision",
      "scope",
      "input",
      "output",
      "ttft_s",
      "post_first_tok_s",
      "wall_s",
    ]);
    let tag = self.tag.as_ref().unwrap();
    for j in scheduler::records(root)? {
      if j["action"] != "bench"
        || !j["tags"]
          .as_array()
          .is_some_and(|v| v.iter().any(|t| *t == *tag))
        || !targets.is_empty() && !targets.iter().any(|t| j["target"] == *t)
        || object
          .as_ref()
          .is_some_and(|(kind, name)| j["kind"] != *kind || j["name"] != *name)
        || self
          .precision
          .as_ref()
          .is_some_and(|p| j["precision"] != *p)
        || self.backend.as_ref().is_some_and(|b| j["backend"] != *b)
      {
        continue;
      }
      if j["state"] != "done" {
        r.warnings
          .push(format!("{} excluded: {}", j["job"], j["state"]));
        continue;
      }
      let dir = Path::new(j["location"].as_str().ok_or("Missing evidence path")?);
      let rows = if dir.join("supervised").is_dir() {
        let run = supervised(dir, false)?;
        r.warnings.extend(run.warnings);
        run.rows
      } else {
        vec![read(&dir.join("report.json"))?["summary"].clone()]
      };
      for mut row in rows {
        if self.input.is_some_and(|n| row["input"] != n) {
          continue;
        }
        if row["scope"].is_null() {
          row["scope"] = json!("generation")
        }
        for field in ["job", "target", "backend", "precision"] {
          row[field] = j[field].clone()
        }
        row["object"] = j["name"].clone();
        r.rows.push(row)
      }
    }
    r.summary = json!({"tag":tag,"rows":r.rows.len()});
    Ok(r)
  }
}
