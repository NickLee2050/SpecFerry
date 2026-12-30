//! Check concrete requests using the same prompt planner as the row runners.
mod checkpoint;
mod dialogue;
mod samples;

use super::{error, manage::Selection, registry::Catalog};
use crate::common::{Query, Report};
pub(crate) use checkpoint::TextTokenizer;
use clap::Args;
pub(crate) use dialogue::Dialogue;
use serde_json::json;
use specferry_inference::prefill::PromptPlan;
use std::{
  fs::File,
  io::{BufRead, BufReader},
  path::{Path, PathBuf},
};

#[derive(Args)]
pub struct Workloads {
  #[command(flatten)]
  selection: Selection,
  #[command(flatten)]
  conversation: dialogue::Options,
  /// Inspect complete JSONL rows from a Qwen Bailian Trace A slice.
  #[arg(long, group = "public_sample", conflicts_with = "input")]
  trace_a: Option<PathBuf>,
  /// Inspect de-identified WildChat-1M JSONL with the local Qwen3.5-9B tokenizer.
  #[arg(
    long,
    group = "public_sample",
    conflicts_with = "input",
    requires = "tokenizer"
  )]
  wildchat: Option<PathBuf>,
  /// Optional eligible post-first tok/s for a 60-second screening estimate only.
  #[arg(long, requires = "public_sample")]
  decode_rate: Option<f64>,
  /// One space-separated sequence of unsigned token IDs per line. Never prints the IDs.
  #[arg(long, group = "input")]
  #[arg(requires_all = ["context_capacity", "tokens_per_pass", "request_caps"])]
  inspect_input: Option<PathBuf>,
  /// Compiled capacity, including the requested output (dialogue default 2048).
  #[arg(long, requires = "input")]
  context_capacity: Option<usize>,
  /// One shared width (dialogue default 128) or one per independent request.
  #[arg(long, requires = "input", value_delimiter = ',')]
  tokens_per_pass: Vec<usize>,
  /// One positive output cap shared by all requests or one per line.
  #[arg(long, requires = "inspect_input", value_delimiter = ',')]
  request_caps: Vec<usize>,
  /// Run at most this many trailing prompt tokens as single steps.
  #[arg(long, requires = "input")]
  m1_tail_only: Option<usize>,
  /// Reject token IDs outside the model vocabulary.
  #[arg(long, requires = "inspect_input")]
  vocabulary_size: Option<u32>,
}

impl Workloads {
  pub(super) fn run(&self, root: &Path) -> Query<Report> {
    let s = &self.selection;
    let sample = self.trace_a.is_some() || self.wildchat.is_some();
    if (self.inspect_input.is_some() || self.conversation.dialogue.is_some() || sample)
      && (s.name.is_some() || !s.targets.is_empty())
    {
      return Err("Use a request file or catalog filters, not both".into());
    }
    if let Some(path) = &self.wildchat {
      let dir = self
        .conversation
        .tokenizer
        .as_deref()
        .ok_or("Missing checkpoint")?;
      return samples::wildchat(path, dir, self.decode_rate);
    }
    if self.conversation.tokenizer.is_some() && self.conversation.dialogue.is_none() {
      return Err("Use --tokenizer with --dialogue or --wildchat".into());
    }
    if let Some(path) = &self.trace_a {
      return samples::trace_a(path, self.decode_rate);
    }
    if let Some(path) = &self.conversation.dialogue {
      let width = match self.tokens_per_pass.as_slice() {
        [] => 128,
        [width] => *width,
        _ => return Err("Expected one width for a dialogue".into()),
      };
      return self.conversation.report(
        path,
        self.context_capacity.unwrap_or(2048),
        width,
        self.m1_tail_only.unwrap_or(0),
      );
    }
    if let Some(path) = &self.inspect_input {
      return self.inspect(BufReader::new(File::open(path).map_err(error)?));
    }
    let db = Catalog::load(root)?;
    db.list("workloads", s.name.as_deref(), &db.targets(&s.targets)?)
  }

  fn inspect(&self, reader: impl BufRead) -> Query<Report> {
    let capacity = self.context_capacity.ok_or("Missing capacity")?;
    let mut report = Report::new(&[
      "request",
      "input",
      "cap",
      "width",
      "wide_blocks",
      "single_rows",
      "padding",
      "remaining",
    ]);
    for (i, line) in reader.lines().enumerate() {
      let request = i + 1;
      let pick = |list: &[usize]| {
        list
          .get(if list.len() == 1 { 0 } else { i })
          .copied()
          .ok_or("Missing width or output cap")
      };
      let cap = pick(&self.request_caps)?;
      let width = pick(&self.tokens_per_pass)?;
      let tokens = line
        .map_err(error)?
        .split_whitespace()
        .map(|s| {
          s.parse::<u32>()
            .ok()
            .filter(|&v| self.vocabulary_size.is_none_or(|limit| v < limit))
            .ok_or_else(|| format!("Invalid token ID for request {request}"))
        })
        .collect::<Query<Vec<_>>>()?;
      let input = tokens.len();
      if cap == 0 || cap > capacity.saturating_sub(input) {
        return Err(format!("Output cap does not fit request {request}"));
      }
      let plan = PromptPlan::new(input, width, self.m1_tail_only.unwrap_or(0), capacity)
        .map_err(|err| format!("Request {request}: {err}"))?;
      let (mut blocks, mut single, mut padding) = (0_usize, 0_usize, 0_usize);
      for (_, ids, wide) in plan.chunks(0, &tokens) {
        if wide {
          blocks += 1;
          padding += width - ids.len();
        } else {
          single += ids.len();
        }
      }
      report.rows.push(json!({
        "request":request,"input":input,"cap":cap,"width":width,"wide_blocks":blocks,
        "single_rows":single,"padding":padding,"remaining":capacity-input-cap,
      }));
    }
    let count = report.rows.len();
    if count == 0
      || [self.tokens_per_pass.len(), self.request_caps.len()]
        .iter()
        .any(|&n| n != 1 && n != count)
    {
      return Err("Expected nonempty requests with one shared or per-request width and cap".into());
    }
    report.summary = json!({"requests":count,"capacity":capacity,"offline":true,"history":0});
    Ok(report)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn check_plans_before_device_admission() {
    let args = Workloads {
      selection: Selection {
        name: None,
        targets: vec![],
      },
      conversation: dialogue::Options::default(),
      trace_a: None,
      wildchat: None,
      decode_rate: None,
      inspect_input: None,
      context_capacity: Some(8),
      tokens_per_pass: vec![4],
      request_caps: vec![3],
      m1_tail_only: Some(1),
      vocabulary_size: Some(5),
    };
    let rows = args.inspect(&b"1 2 3 4 1\n1 2 3\n"[..]).unwrap().rows;
    assert_eq!(rows[0]["single_rows"], 1);
    assert_eq!(rows[0]["remaining"], 0);
    assert_eq!(rows[1]["padding"], 1);
    for invalid in ["", "1\n\n", "5", "1 1 1 1 1 1"] {
      assert!(args.inspect(invalid.as_bytes()).is_err());
    }
    let pair = Workloads {
      request_caps: vec![2, 1],
      tokens_per_pass: vec![1, 4],
      ..args
    };
    assert!(pair.inspect(&b"1 2\n"[..]).is_err());
    assert!(pair.inspect(&b"1 2\n1 2 3\n"[..]).is_ok());
  }
}
