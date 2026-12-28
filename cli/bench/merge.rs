//! Refresh a copy of the reviewed ledger without promoting live or unverified measurements.
mod cell;

use crate::catalog::records::{lines, released, samples};
use crate::common::{child, Report};
use crate::platform::LEDGER;
use cell::{admits, priority, schedule, summarize, validate};
use clap::Args;
use serde_json::{json, Value};
use specferry_inference::Result;
use std::{
  collections::{BTreeMap, BTreeSet},
  fs,
  path::{Path, PathBuf},
};

#[derive(Args)]
pub struct Merge {
  #[arg(long)]
  ledger: Option<PathBuf>,
  /// Reviewed alias and queue directory. Repeat in selection order.
  #[arg(long="in-queue",visible_alias="queue",num_args=2,
    action=clap::ArgAction::Append,value_names=["ALIAS","DIR"])]
  queue: Vec<String>,
  #[arg(long, num_args = 1.., required = true)]
  fixtures: Vec<PathBuf>,
  #[arg(long)]
  output: PathBuf,
  /// Greedy comparison pairs with explicit samples and card counts.
  #[arg(long)]
  screens: Option<PathBuf>,
}

fn text(v: &Value) -> String {
  match v {
    Value::String(s) => s.clone(),
    Value::Null => String::new(),
    _ => v.to_string(),
  }
}

fn count(row: &Value, key: &str) -> Result<usize> {
  Ok(text(&row[key]).parse()?)
}

fn number(row: &Value, key: &str) -> Result<f64> {
  let n: f64 = text(&row[key]).parse()?;
  if !n.is_finite() {
    return Err(format!("Invalid {key}").into());
  }
  Ok(n)
}

type Issues = BTreeSet<(String, String)>;

fn update(
  root: &Path,
  alias: &str,
  fixtures: &[PathBuf],
  rows: &mut [Value],
  issues: &mut Issues,
  report: &mut Report,
) -> Result<()> {
  let mut done = BTreeMap::new();
  if !root.join("evidence/tasks.tsv").try_exists()? {
    return Ok(());
  }
  let events = lines(&child(root, "evidence/tasks.tsv")?, report)?;
  for event in events.lines() {
    let fields = event.split('\t').collect::<Vec<_>>();
    let &[_, tag, state, n] = fields.as_slice() else {
      return Err("Malformed task".into());
    };
    if matches!(
      state,
      "decode-deferred"
        | "no-eligible-seed"
        | "unsupported"
        | "blocked"
        | "admission-blocked"
        | "failed"
        | "halt"
    ) || state.contains("review-")
      || state.contains("mismatch")
      || (state == "stopped" && n != "0")
    {
      issues.insert((format!("{alias}/{tag}"), format!("{state} ({n})")));
    }
    if state
      .split(',')
      .all(|s| matches!(s, "exact" | "prefix" | "observed" | "diagnostic"))
    {
      done.insert(tag, n.parse::<usize>()?);
    } else {
      done.remove(tag);
    }
  }
  if done.is_empty() {
    return Ok(());
  }
  let mut batches = BTreeMap::<String, Vec<Value>>::new();
  for row in samples(root, "samples", report)? {
    batches.entry(text(&row["tag"])).or_default().push(row)
  }
  if !report.errors.is_empty() {
    return Err(report.errors[0].clone().into());
  }
  let mut handled = BTreeSet::new();
  for tag in events.lines().filter_map(|line| line.split('\t').nth(1)) {
    let Some(&expected) = done.get(tag) else {
      continue;
    };
    if !handled.insert(tag) {
      continue;
    }
    if !tag
      .bytes()
      .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
      || matches!(tag, "" | "." | "..")
    {
      return Err("Invalid task tag".into());
    }
    let dir = root.join("results").join(tag);
    let batch = batches.remove(tag).unwrap_or_default();
    let source = format!("{alias}/{tag}");
    if batch.len() != expected
      || dir.is_symlink()
      || root.join("results").is_symlink()
      || !released(&dir)
    {
      issues.insert((source, "incomplete execution or release".into()));
      continue;
    }
    let cmd =
      shlex::split(&fs::read_to_string(child(&dir, "command")?)?).ok_or("Invalid command")?;
    let mut groups = BTreeMap::<_, Vec<Value>>::new();
    for row in batch {
      let n = count(&row, "input")?;
      let cap = count(&row, "limit")?;
      if !admits(n, cap) {
        continue;
      }
      validate(&row, fixtures)?;
      let group = (
        text(&row["model"]),
        text(&row["backend"]),
        text(&row["precision"]),
        n,
        cap,
        count(&row, "capacity")?,
        schedule(&row, &cmd)?,
      );
      groups.entry(group).or_default().push(row);
    }
    for ((model, backend, precision, n, _, _, path), group) in groups {
      if group
        .iter()
        .any(|r| r["ids"] != group[0]["ids"] || r["stop"] != group[0]["stop"])
      {
        issues.insert((source.clone(), format!("divergent repeats at {n}")));
        continue;
      }
      let next = summarize(&group, path, alias)?;
      let prev = rows
        .iter_mut()
        .find(|r| {
          r["model"] == model
            && r["backend"] == backend
            && r["decoder"] == precision
            && count(r, "input").ok() == Some(n)
        })
        .ok_or("Missing cell")?;
      if prev["scope"] == "excluded-capacity" {
        continue;
      }
      if next["scope"] == "diagnostic"
        && matches!(prev["scope"].as_str(), Some("repeated" | "single"))
      {
        issues.insert((source.clone(), "diagnostic retained outside control".into()));
      } else if priority(&next)? > priority(prev)? {
        *prev = next
      }
    }
  }
  Ok(())
}

type Table = Vec<Vec<String>>;

fn matched(pair: &Value, fixtures: &[PathBuf]) -> Result<(Vec<String>, Vec<String>)> {
  let side = |name: &str, backend: &str| -> Result<Value> {
    let arm = &pair[name];
    let source = arm["source"].as_str().ok_or("Missing source")?;
    let rows = arm["samples"].as_array().ok_or("Missing samples")?;
    if arm["policy"] != "greedy" || count(arm, "cards")? == 0 {
      return Err("Expected greedy screen".into());
    }
    for row in rows {
      validate(row, fixtures)?;
      if row["backend"] != backend
        || row["tag"] != source.rsplit('/').next().unwrap()
        || !(row["comparison"].is_null()
          || row["comparison"] == "observed"
          || row["comparison"] == "exact")
      {
        return Err("Unverified screen source or comparison".into());
      }
    }
    let mut result = summarize(rows, "screen", source.split('/').next().unwrap())?;
    if result["scope"] == "diagnostic" {
      return Err("Diagnostic screen".into());
    }
    result["cards"] = arm["cards"].clone();
    Ok(result)
  };
  let a = side("spec", "SpecFerry")?;
  let b = side("session", "Session")?;
  let same = |k: &str| {
    text(&pair["spec"]["samples"][0][k])
      .split_whitespace()
      .eq(text(&pair["session"]["samples"][0][k]).split_whitespace())
  };
  let fields = ["model", "input", "cap", "output", "stop"];
  if !same("prompt_ids") || fields.iter().any(|&k| text(&a[k]) != text(&b[k])) {
    return Err("Unmatched workloads".into());
  }
  let mut headers = fields.map(String::from).to_vec();
  let mut values = fields.map(|k| text(&a[k])).to_vec();
  headers.push("same_ids".into());
  values.push(if same("ids") { "True" } else { "False" }.into());
  for (name, row) in [("spec", &a), ("session", &b)] {
    for k in [
      "cards",
      "source",
      "decoder",
      "capacity",
      "runs",
      "ttft_s",
      "wall_s",
      "decode_tok_s",
    ] {
      headers.push(format!("{name}_{k}"));
      values.push(text(&row[k]));
    }
  }
  for k in ["ttft_s", "wall_s", "decode_tok_s"] {
    let (x, y) = if k == "decode_tok_s" {
      (&b, &a)
    } else {
      (&a, &b)
    };
    headers.push(format!("{k}_gap"));
    values.push(if x[k].is_null() || y[k].is_null() {
      String::new()
    } else {
      format!("{:.4}", number(x, k)? / number(y, k)?)
    })
  }
  Ok((headers, values))
}

fn write(path: &Path, table: Table) -> Result<()> {
  let file = fs::OpenOptions::new()
    .create_new(true)
    .write(true)
    .open(path)?;
  let mut out = csv::WriterBuilder::new().delimiter(b'\t').from_writer(file);
  for row in table {
    out.write_record(row)?
  }
  out.flush()?;
  Ok(())
}

impl Merge {
  pub(super) fn run(&self, location: &Path) -> Result<Report> {
    let mut report = Report::new(&[
      "backend",
      "executed",
      "eligible",
      "diagnostic",
      "excluded_capacity",
    ]);
    let default = location.join(LEDGER);
    let path = self.ledger.as_ref().unwrap_or(&default);
    let (mut reader, header) = crate::platform::rk1828::ledger::open(path)?;
    let mut rows = vec![];
    let mut keys = BTreeSet::new();
    let fields = ["model", "backend", "decoder", "input"];
    for record in reader.records() {
      let mut row = json!({});
      for (k, v) in header.iter().zip(record?.iter()) {
        row[k] = json!(v)
      }
      let key = fields.map(|k| text(&row[k]));
      count(&row, "input")?;
      if key.iter().any(String::is_empty) || !keys.insert(key) {
        return Err("Invalid or duplicate cell".into());
      }
      rows.push(row)
    }
    if rows.is_empty() {
      return Err("Empty ledger".into());
    }
    fs::create_dir_all(&self.output)?;
    let out = self.output.canonicalize()?;
    let mut issues = Issues::new();
    for pair in self.queue.chunks_exact(2) {
      let root = Path::new(&pair[1]).canonicalize()?;
      if !root.join("evidence").is_dir() || out.starts_with(&root) {
        return Err("Expected queue and separate output".into());
      }
      update(
        &root,
        &pair[0],
        &self.fixtures,
        &mut rows,
        &mut issues,
        &mut report,
      )?;
    }
    let mut ledger = vec![header.iter().map(String::from).collect()];
    let mut exceptions = vec![["model", "backend", "decoder", "input", "source", "reason"]
      .map(String::from)
      .to_vec()];
    let widths = rows
      .iter()
      .map(|r| text(&r["decoder"]))
      .collect::<BTreeSet<_>>();
    let mut features = vec![vec!["model".into(), "backend".into(), "path".into()]];
    features[0].extend(widths.iter().cloned());
    let mut profiles = BTreeMap::new();
    let mut counts = BTreeMap::<String, [usize; 4]>::new();
    for row in &rows {
      ledger.push(header.iter().map(|k| text(&row[k])).collect());
      let mut cell = fields.map(|k| text(&row[k])).to_vec();
      let [executed, eligible, diagnostic, excluded] = counts.entry(cell[1].clone()).or_default();
      let ran = count(row, "runs")? > 0;
      if row["scope"] == "excluded-capacity" {
        *excluded += 1
      } else {
        *eligible += 1;
        *executed += usize::from(ran);
        *diagnostic += usize::from(row["scope"] == "diagnostic")
      }
      let path = if text(&row["path"]).is_empty() {
        text(&row["scope"])
      } else {
        text(&row["path"])
      };
      let profile = vec![cell[0].clone(), cell[1].clone(), path];
      let i = *profiles.entry(profile.clone()).or_insert_with(|| {
        let mut entry = profile;
        entry.resize(features[0].len(), String::new());
        features.push(entry);
        features.len() - 1
      });
      let col = widths.iter().position(|w| w == &cell[2]).unwrap() + 3;
      let value = &mut features[i][col];
      if !value.is_empty() {
        value.push(' ')
      }
      value.push_str(&format!(
        "{}@{}:{}",
        cell[3],
        text(&row["capacity"]),
        text(&row["scope"])
      ));
      if !ran || row["scope"] == "diagnostic" {
        cell.extend([text(&row["source"]), text(&row["scope"])]);
        exceptions.push(cell);
      }
    }
    for (source, reason) in issues {
      let mut row = vec![String::new(); 4];
      row.extend([source, reason]);
      exceptions.push(row)
    }
    let mut files = vec![
      ("ledger.tsv", ledger),
      ("exceptions.tsv", exceptions),
      ("features.tsv", features),
    ];
    if let Some(screen) = &self.screens {
      let pairs: Vec<Value> = serde_json::from_slice(&fs::read(screen)?)?;
      if pairs.is_empty() {
        return Err("Empty screen list".into());
      }
      let mut table = vec![];
      for pair in pairs {
        let (cols, data) = matched(&pair, &self.fixtures)?;
        if table.is_empty() {
          table.push(cols)
        }
        table.push(data);
      }
      files.push(("matched.tsv", table))
    }
    for (name, table) in files {
      write(&out.join(name), table)?
    }
    for (backend, [executed, eligible, diagnostic, excluded]) in counts {
      report.rows.push(
        json!({"backend":backend,"executed":executed,"eligible":eligible,
        "diagnostic":diagnostic,"excluded_capacity":excluded}),
      );
    }
    report.summary = json!({"output":out,"cells":rows.len()});
    Ok(report)
  }
}

#[cfg(test)]
mod tests;
