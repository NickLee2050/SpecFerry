mod codebase;

use super::{
  error,
  history::{self, supervised},
  manage::Selection,
  registry::Catalog,
};
use crate::experiments::{accept, record, timing, validation};
use crate::{
  common::{Query, Report},
  scheduler, validate,
};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::{
  fs,
  path::{Path, PathBuf},
};

#[derive(Subcommand)]
pub enum Analyze {
  /// Count source files and physical lines, optionally comparing Git revisions.
  Codebase(codebase::Codebase),
  /// Inspect model structure and lifecycle.
  Model(Selection),
  /// Inspect registered operators.
  Operator(Selection),
  /// Inspect per-core static memory estimates in a build evidence directory.
  Compilation {
    #[command(flatten)]
    source: Source,
    /// Assign single-core graphs to cards and cores using byte budgets from a JSON file.
    #[arg(long, conflicts_with_all = ["job","artifact"])]
    balance: Option<PathBuf>,
    /// Read published reports and weight sizes on the compile host without copying weights.
    #[arg(long, requires = "job", conflicts_with = "balance")]
    remote: bool,
  },
  /// Read measurements, replay timings or host traces, or compare matched requests.
  Performance {
    #[command(flatten)]
    metrics: Metrics,
    /// Breakdown prefers measurements, then one released diagnostic trace (--tag to select).
    /// Compare two observed queues in baseline,candidate order with --in-queue.
    /// Timeline measures controller work and overlap on one monotonic clock.
    #[arg(long, value_parser=["summary","breakdown","compare","timeline","sdk"],
      default_value="summary")]
    view: String,
    #[command(flatten)]
    run: Observed,
    /// Recalculate a released shared-expert replay from its raw timings and tensors.
    #[arg(long,requires="tag",conflicts_with_all=["model","program","operator","candidate"])]
    recompute: bool,
    /// Explicit FP32 replay reference if the model package lives outside the run.
    #[arg(long, requires = "recompute")]
    reference: Option<PathBuf>,
  },
  /// Inspect recorded token IDs, accuracy or compare raw tensors and snapshots.
  Output(Output),
  /// Summarize requests or check validation evidence at three independent stages.
  Coverage {
    #[command(flatten)]
    metrics: Metrics,
    /// Read validation JSONL, a ledger or a recorded run. Never launch tests.
    #[arg(long,value_parser=["summary","validation"],default_value="summary")]
    view: String,
    #[command(flatten)]
    run: Observed,
  },
  /// Browse archived sources and recorded task names.
  Runs(crate::catalog::Experiments),
  /// Summarize coverage and recorded recovery constraints.
  Context,
  #[command(flatten)]
  Study(crate::bench::Study),
}
#[derive(Args)]
pub struct Observed {
  /// Read observed bench queues by name. Repeat for performance or coverage.
  #[arg(long="in-queue",visible_alias="queue",value_delimiter=',',
    conflicts_with_all=["job","artifact"])]
  queue: Vec<String>,
}
impl Observed {
  fn select(&self, root: &Path) -> Query<PathBuf> {
    match self.queue.as_slice() {
      [key] => scheduler::observed_location(root, key),
      [] => Ok(root.into()),
      _ => Err("Select just one observed queue for this action".into()),
    }
  }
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
  fn bench(&self, root: &Path) -> Query<(PathBuf, Option<usize>)> {
    if let Some(job) = &self.job {
      let (dir, number) = scheduler::evidence_attempt(root, job, Some("bench"))?;
      Ok((dir, Some(number)))
    } else {
      Ok((self.resolve(root, "bench")?, None))
    }
  }

  fn identify(&self, report: &mut Report, attempt: Option<usize>) {
    if let Some(number) = attempt {
      for entry in report
        .rows
        .iter_mut()
        .chain(std::iter::once(&mut report.summary))
      {
        entry["workflow_job"] = json!(self.job);
        entry["attempt"] = json!(number);
      }
    }
  }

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
  /// Allow only these differences when pairing two observed queues.
  #[arg(long, value_delimiter=',', value_parser=["width","schedule"], requires="queue")]
  vary: Vec<String>,
  /// Group coverage by execution path, or show passed/tested cases per validation stage.
  #[arg(long)]
  features: bool,
  /// Select a recorded request tag or a set of workflow jobs.
  #[arg(long)]
  tag: Option<String>,
  #[arg(long,value_parser=["markdown","table"],default_value="table")]
  format: String,
}

#[derive(Args)]
pub struct Output {
  #[command(flatten)]
  source: Source,
  #[command(flatten)]
  run: Observed,
  #[arg(long,value_parser=["tokens","error","numerics"])]
  view: Option<String>,
  /// Compare a JSONL list of tensor or snapshot pairs, with paths relative to the list.
  #[arg(long, conflicts_with_all=[
    "reference", "actual", "job", "artifact", "queue", "dtype", "elements", "row_elements",
    "bitwise", "snapshots", "atol", "rtol",
  ])]
  batch: Option<PathBuf>,
  /// Maximum comparison threads (default 1). Limited by available CPUs, memory and files.
  #[arg(long)]
  threads: Option<std::num::NonZeroUsize>,
  /// Floating-point comparison kernel. Auto detects available CPU features.
  #[arg(long)]
  kernel: Option<validate::Kernel>,
  /// Reference tensor or snapshots. For NP101 Qwen use the request and reference directory.
  #[arg(long, requires = "actual")]
  reference: Option<PathBuf>,
  /// Compare flat directories of matching tensors. Infer each dtype from its file extension.
  #[arg(long,requires="reference",conflicts_with_all=["dtype","elements","row_elements"])]
  snapshots: bool,
  /// Compare NP101 Qwen snapshots and visible K/V positions using the fixed tolerances.
  #[arg(long, requires = "reference", conflicts_with_all = [
    "batch", "snapshots", "dtype", "elements", "row_elements", "bitwise", "atol", "rtol",
  ])]
  np101_qwen: bool,
  /// Measured tensor or snapshot directory.
  #[arg(long, requires = "reference")]
  actual: Option<PathBuf>,
  #[arg(long, requires = "reference")]
  dtype: Option<validate::Dtype>,
  /// Require exactly this many values in each tensor.
  #[arg(long, requires = "reference")]
  elements: Option<u64>,
  /// Also compare each contiguous row of this many elements, with zero-based row and column.
  #[arg(long, requires = "reference", value_parser=clap::value_parser!(u64).range(1..))]
  row_elements: Option<u64>,
  #[arg(long, requires = "reference", conflicts_with = "bitwise")]
  atol: Option<f64>,
  #[arg(long, requires = "reference", conflicts_with = "bitwise")]
  rtol: Option<f64>,
  #[arg(long, requires = "reference")]
  bitwise: bool,
  /// Fail on unequal values. Explicit bitwise or tolerance checks also enforce this.
  #[arg(long)]
  check: bool,
}

impl Output {
  fn compare(&self) -> Query<Report> {
    if !self.run.queue.is_empty()
      || self.source.job.is_some()
      || self.source.artifact.is_some()
      || self.view.as_deref() == Some("tokens")
    {
      return Err("Raw tensor comparisons require explicit paths only".into());
    }
    let mut comparator = validate::Comparator::new(
      self.threads.map_or(1, |n| n.get()),
      self.kernel.unwrap_or(validate::Kernel::Auto),
    )
    .map_err(error)?;
    if let Some(batch) = &self.batch {
      return comparator.batch(batch, self.check).map_err(error);
    }
    let reference = self.reference.as_ref().ok_or("Missing --reference")?;
    let actual = self.actual.as_ref().ok_or("Missing --actual")?;
    if self.np101_qwen {
      return comparator.np101_qwen(reference, actual).map_err(error);
    }
    let atol = self.atol.unwrap_or_default();
    let rtol = self.rtol.unwrap_or_default();
    let mut report = if self.snapshots {
      comparator.snapshots(reference, actual, atol, rtol, self.bitwise)
    } else {
      comparator.tensor(&validate::Validate {
        expected: reference.clone(),
        actual: actual.clone(),
        prefixes: None,
        dtype: self.dtype.ok_or("Missing --dtype")?,
        elements: self.elements,
        row_elements: self.row_elements,
        atol,
        rtol,
        bitwise: self.bitwise,
      })
    }
    .map_err(error)?;
    validate::apply_check(
      &mut report,
      self.check || self.bitwise || self.atol.is_some() || self.rtol.is_some(),
    );
    Ok(report)
  }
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
impl Analyze {
  pub fn markdown(&self) -> bool {
    matches!(
      self,
      Self::Performance { metrics, .. } | Self::Coverage { metrics, .. }
        if metrics.format == "markdown"
    )
  }
  pub fn validate_arguments(&self) -> Query<()> {
    if let Self::Output(output) = self {
      if output.reference.is_none()
        && output.batch.is_none()
        && (output.check || output.threads.is_some() || output.kernel.is_some())
      {
        return Err("--check, --threads and --kernel require --reference or --batch".into());
      }
    }
    if let Self::Performance {
      metrics: m,
      view,
      run,
      ..
    }
    | Self::Coverage {
      metrics: m,
      view,
      run,
    } = self
    {
      if m.features && !matches!(self, Self::Coverage { .. }) {
        return Err("--features requires analyze coverage".into());
      }
      if matches!(
        self,
        Self::Performance {
          recompute: true,
          ..
        }
      ) && view != "breakdown"
      {
        return Err("Use analyze performance --view breakdown --tag CASE --recompute".into());
      }
      if view != "compare" && !m.vary.is_empty() {
        return Err("--vary requires --view compare".into());
      }
      if view == "compare" && !run.queue.is_empty() {
        if run.queue.len() != 2
          || m.candidate.is_some()
          || [&m.backend, &m.precision]
            .iter()
            .any(|v| v.as_deref().is_some_and(|s| s.contains(',')))
        {
          return Err("Choose two queues as the sole comparison axis: --in-queue A,B".into());
        }
      } else if view == "compare" {
        m.comparison(m.model.clone()).axis()?;
      } else if m.candidate.is_some() {
        return Err("--candidate requires --view compare".into());
      }
    }
    Ok(())
  }
  pub fn run(&self, root: &Path) -> Query<Report> {
    match self {
      Self::Codebase(c) => c.run(root),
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
      Self::Compilation {
        source,
        balance,
        remote,
      } => {
        if *remote {
          let job = source.job.as_deref().ok_or("--remote requires --of-job")?;
          let name = scheduler::published_package(root, job)?;
          let data = crate::remote::compiler_reports(&name)?;
          return history::remote_compilation(job, &name, &data);
        }
        if let Some(path) = balance {
          return super::placement::plan(path);
        }
        let dir = source.resolve(root, "compile")?;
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
        if a.reference.is_some() || a.batch.is_some() {
          return a.compare();
        }
        let (path, attempt) = a.source.bench(&a.run.select(root)?)?;
        let dir = evidence(&path);
        if dir.join("accuracy").is_file() && a.view.as_deref() != Some("tokens") {
          return history::accuracy(&dir);
        }
        if matches!(a.view.as_deref(), Some("error" | "numerics")) {
          return Err("No recorded reference. Supply --reference, --actual and --dtype".into());
        }
        let mut report = if dir.join("plan").is_file() {
          history::generation(&dir, true)?
        } else {
          supervised(&path, true)?
        };
        a.source.identify(&mut report, attempt);
        Ok(report)
      }
      Self::Performance {
        metrics: m,
        view,
        run,
        recompute,
        reference,
      } => {
        if matches!(view.as_str(), "timeline" | "sdk") {
          if m.backend.is_some()
            || m.precision.is_some()
            || m.input.is_some()
            || m.model.is_some()
            || m.operator.is_some()
            || m.program.is_some()
            || !m.targets.is_empty()
            || m.source.job.is_some()
            || m.source.artifact.is_some()
          {
            return Err(
              "Select one controller with --location or --in-queue and optional --tag".into(),
            );
          }
          if view == "sdk" {
            if !run.queue.is_empty() || m.tag.is_some() {
              return Err("SDK summaries read a JSON file or stdin".into());
            }
            return crate::platform::np101::sdk_summary::report(root);
          }
          history::timeline::read_spans(&run.select(root)?, m.tag.as_deref())
        } else if *recompute {
          let path = run.select(root)?;
          if m.backend.is_some()
            || m.precision.is_some()
            || m.input.is_some()
            || !m.targets.is_empty()
            || m.source.job.is_some()
            || m.source.artifact.is_some()
          {
            return Err("Select one recorded RK1828 run and tag only".into());
          }
          history::recompute(
            &path,
            m.tag.as_deref().ok_or("Missing tag")?,
            reference.as_deref(),
          )
        } else {
          m.run(root, run, false, view)
        }
      }
      Self::Coverage { metrics, run, view } => metrics.run(root, run, true, view),
    }
  }
}
impl Metrics {
  fn stage_trace(&self, mut trace: Report, targets: &[String], queued: bool) -> Query<Report> {
    if self.model.is_some()
      || self.backend.is_some()
      || self.precision.is_some()
      || (!queued && self.tag.is_some())
      || targets.iter().any(|target| target != history::TRACE_TARGET)
    {
      return Err("A raw stage trace only supports --input and --target rk1828".into());
    }
    trace
      .rows
      .retain(|row| self.input.is_none_or(|n| row["input"] == n));
    history::identify_trace(&mut trace);
    Ok(trace)
  }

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

  fn label(row: &Value) -> Option<&str> {
    row["tag"].as_str().or_else(|| row["job"].as_str())
  }

  fn includes(
    &self,
    row: &Value,
    targets: &[String],
    model: Option<&str>,
    label: Option<&str>,
  ) -> bool {
    (targets.is_empty() || targets.iter().any(|id| row["target"] == *id))
      && self.tag.as_deref().is_none_or(|s| label == Some(s))
      && accept(row, "model", model)
      && accept(row, "backend", self.backend.as_deref())
      && accept(row, "decoder", self.precision.as_deref())
      && self.input.is_none_or(|n| row["input"] == n)
  }

  // Only a single observed queue can point to a raw stage trace. Prefer its measured rows.
  fn trace_if_unmatched(
    &self,
    location: &Path,
    queue: &str,
    view: &str,
    coverage: bool,
    report: &mut Report,
  ) -> Query<Option<Report>> {
    let tag = self.tag.as_deref();
    if report
      .rows
      .iter()
      .any(|row| row["scope"] != "unparsed" && tag.is_none_or(|s| Self::label(row) == Some(s)))
    {
      return Ok(None);
    }
    if location.join("evidence/plan").is_file() {
      if view == "breakdown" && (tag.is_some() || report.errors.is_empty()) {
        if let Some(trace) =
          history::stage_trace::observed(location, queue, tag, self.input, report)?
        {
          return Ok(Some(trace));
        }
      } else if !coverage && view == "summary" {
        history::stage_trace::suggest(location, queue, tag, report)?;
      }
    }
    if tag.is_some() {
      let labels = report
        .rows
        .iter()
        .filter_map(Self::label)
        .collect::<std::collections::BTreeSet<_>>();
      return Err(format!(
        "Unknown --tag in {queue}. Available labels: {labels:?}"
      ));
    }
    Ok(None)
  }

  fn summarize_history(
    &self,
    mut r: Report,
    run: &Observed,
    view: &str,
    coverage: bool,
  ) -> Query<Report> {
    if view == "compare" {
      return history::compare_queues(r, &run.queue, &self.vary);
    } else if view == "validation" {
      r = validation::summarize(r, self.features);
    } else if coverage {
      r.rows.retain(|row| {
        row["source_type"] != "experiment"
          && matches!(row["scope"].as_str(), Some("generation" | "turn"))
      });
      let mut groups = history::generation_coverage(&r.rows, self.input, self.features);
      groups.errors = r.errors;
      groups.warnings = r.warnings;
      groups.summary["source_type"] = r.summary["source_type"].clone();
      r = groups;
    } else {
      timing::summarize(&mut r);
      if view == "breakdown" {
        r.extend_columns(&[
          "conversation",
          "turn",
          "reused_tokens",
          "new_prefill_tokens",
          "second_token_wait_s",
          "width",
          "schedule",
          "wide_rows",
          "single_rows",
          "prime_s",
          "state_write_s",
          "history_status",
          "setup_s",
          "reset_s",
        ]);
      }
      // A single tag may select only dialogue rows from a queue of several experiment types.
      if !r.rows.is_empty() {
        r.omit_absent_columns();
      }
    }
    Ok(r)
  }

  fn run(&self, root: &Path, run: &Observed, coverage: bool, view: &str) -> Query<Report> {
    let (path, attempt) = self.source.bench(root)?;
    if run.queue.is_empty() && path.is_file() && path.to_string_lossy().ends_with(record::SUFFIX) {
      if coverage || view == "compare" || self.operator.is_some() || self.program.is_some() {
        return Err("Use a performance summary for a standalone experiment".into());
      }
      let mut report = record::inspect(&path)?;
      report.rows.retain(|row| {
        self.includes(
          row,
          &self.targets,
          self.model.as_deref(),
          row["job"].as_str(),
        )
      });
      return Ok(report);
    }
    if view == "breakdown" {
      let trace = if run.queue.is_empty() && path.is_file() {
        history::stage_trace::load(&path)?
      } else {
        None
      };
      if let Some(trace) = trace {
        return self.stage_trace(trace, &self.targets, false);
      }
    }
    let dir = evidence(&path);
    let db = Catalog::load(root)?;
    let targets = db.targets(&self.targets)?;
    let model = self
      .model
      .as_ref()
      .map(|m| db.resolve("models", m))
      .transpose()?;
    if self.tag.is_some()
      && run.queue.is_empty()
      && self.source.job.is_none()
      && self.source.artifact.is_none()
      && crate::common::repository(root)
    {
      if coverage || view == "compare" {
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
    let compare = view == "compare";
    let validate = view == "validation";
    let indexed = validate
      && run.queue.is_empty()
      && self.source.job.is_none()
      && self.source.artifact.is_none()
      && validation::is_index(&path);
    let replay = dir.join("plan").is_file() || !run.queue.is_empty();
    let scheduled = path.join("supervised").is_dir() || path.join("control/jobs").is_file();
    let native = path.join("report.json").is_file() && !scheduled;
    if indexed || replay || scheduled {
      if compare && run.queue.is_empty() {
        return Err("Use a ledger or --in-queue A,B for cross-run comparisons".into());
      }
      let mut r = if indexed {
        validation::load(&path)?
      } else if replay {
        let locations = if run.queue.is_empty() {
          vec![path.clone()]
        } else {
          scheduler::observed_locations(root, &run.queue)?
        };
        let mut report = history::observations(&locations, &run.queue, view)?;
        if let ([queue], [location]) = (run.queue.as_slice(), locations.as_slice()) {
          if let Some(trace) =
            self.trace_if_unmatched(location, queue, view, coverage, &mut report)?
          {
            return self.stage_trace(trace, &targets, true);
          }
        }
        report
      } else {
        supervised(&path, false)?
      };
      let count = r.rows.len();
      if !indexed {
        history::identify_trace(&mut r);
      }
      r.rows
        .retain(|row| self.includes(row, &targets, model.as_deref(), Self::label(row)));
      if count != r.rows.len() {
        if let Some(obj) = r.summary.as_object_mut() {
          obj.remove("turnaround_ratio");
          obj.remove("turnaround_basis");
        }
        r.summary["filtered"] = json!(true);
      }
      r = self.summarize_history(r, run, view, coverage)?;
      self.source.identify(&mut r, attempt);
      return Ok(r);
    }
    let mut report = self.ledger(&path, model, &targets, view, coverage, native)?;
    self.source.identify(&mut report, attempt);
    Ok(report)
  }

  fn ledger(
    &self,
    path: &Path,
    model: Option<String>,
    targets: &[String],
    view: &str,
    coverage: bool,
    native: bool,
  ) -> Query<Report> {
    let compare = view == "compare";
    let validate = view == "validation";
    if native
      && (model.is_some()
        || self.backend.is_some()
        || self.precision.is_some()
        || self.input.is_some()
        || compare
        || coverage)
    {
      return Err("This source is a single execution. Use a ledger for cross-run filters".into());
    }
    let mut r = if native {
      let data = read(&path.join("report.json"))?;
      let mut r = Report::new(&["job", "wall_s", "scope"]);
      r.summary = data["summary"].clone();
      r
    } else {
      let c = self.comparison(model);
      if coverage && !validate {
        crate::experiments::coverage(
          path,
          &crate::experiments::Coverage {
            filters: c.filters,
            features: self.features,
          },
        )?
      } else if compare {
        crate::experiments::compare(path, &c)?
      } else {
        crate::experiments::results(path, &c.filters)?
      }
    };
    if !targets.is_empty() {
      if native && !targets.iter().any(|s| s == "native") {
        return Err("The selected record is a native control".into());
      }
      // A comparison may span two targets. Never select it by the baseline alone.
      let fields: &[&str] = if compare {
        &["base_target", "new_target"]
      } else {
        &["target"]
      };
      r.rows.retain(|row| {
        let mut ids = fields.iter().filter_map(|k| row[*k].as_str()).peekable();
        ids.peek().is_some() && ids.all(|id| targets.iter().any(|t| t == id))
      });
      if r.rows.is_empty() && !native {
        r.summary = json!({"matched":0})
      }
      for t in targets {
        if !native && !r.rows.iter().any(|v| fields.iter().any(|k| v[*k] == *t)) {
          r.warnings
            .push(format!("No matching records for {t} at this location"))
        }
      }
    }
    if self.tag.is_some() {
      return Err("Request tags require supervised measurements".into());
    }
    if validate {
      r = validation::summarize(r, self.features);
    }
    if view == "breakdown" && !native {
      let mut phases = Report::new(&[
        "target",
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
        r.errors.extend(run.errors);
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
        if row["backend"].is_null() {
          row["backend"] = j["backend"].clone();
        }
        if !accept(&row, "backend", self.backend.as_deref()) {
          continue;
        }
        row["process_job"] = row["job"].clone();
        row["attempt"] = j["attempt"].clone();
        for field in ["job", "target", "precision"] {
          row[field] = j[field].clone()
        }
        row["object"] = j["name"].clone();
        r.rows.push(row)
      }
    }
    r.summary = json!({"tag":tag,"rows":r.rows.len()});
    timing::summarize(&mut r);
    Ok(r)
  }
}
