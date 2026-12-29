//! Build the next turn from actual answer IDs, including template edits to history.
mod evidence;

use super::{error, Query, Report};
use clap::Args;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::json;
use specferry_inference::prefill::PromptPlan;
use std::{
  fs::{self, OpenOptions},
  io::Write,
  os::unix::fs::OpenOptionsExt,
  path::{Path, PathBuf},
  process::{Command, Stdio},
};

pub(super) const CHECKPOINT: &str = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a";
const STOP_IDS: [u32; 2] = [248046, 248044];

#[derive(Args, Default)]
pub(super) struct Options {
  /// Preview a dialogue TOML. Do not print messages, answers or IDs.
  #[arg(long, group = "input", requires = "tokenizer")]
  pub(super) dialogue: Option<PathBuf>,
  /// Local Qwen3.5-9B checkpoint directory, including tokenizer.json and chat_template.jinja.
  #[arg(long)]
  pub(super) tokenizer: Option<PathBuf>,
  /// One answer per line, including EOS. Use space-separated IDs or bound generation JSONL.
  #[arg(long, requires = "dialogue")]
  answers: Option<PathBuf>,
  /// Explicitly show questions, decoded answers and checks for your own authored dialogue.
  #[arg(long, requires = "answers")]
  show_answers: bool,
  /// Save the next complete prompt to a new private file. Never export estimated history.
  #[arg(long, requires = "dialogue")]
  export_input: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Dialogue {
  #[serde(skip)]
  checkout: Option<PathBuf>,
  task: String,
  split: String,
  source: String,
  turns: Vec<Turn>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
  user: String,
  check: String,
  cap: usize,
}

#[derive(Default, Deserialize)]
struct Rendered {
  prompt: Option<Vec<u32>>,
  user_tokens: usize,
  base_tokens: usize,
  answer: Option<String>,
  invalid: Option<String>,
  characters: Option<usize>,
  repeated: Option<bool>,
}

impl Dialogue {
  pub(crate) fn from_plan(path: &Path, root: &Path) -> Query<Self> {
    let mut script = Self::read(path)?;
    if !root.as_os_str().is_empty() {
      script.checkout = Some(root.to_owned());
    }
    Ok(script)
  }

  pub(crate) fn read(path: &Path) -> Query<Self> {
    // TOML's full error message contains the source line. Keep private text off stderr.
    let script: Self = toml::from_str(&fs::read_to_string(path).map_err(error)?)
      .map_err(|_| "Invalid dialogue TOML")?;
    if !matches!(
      script.task.as_str(),
      "rewrite" | "meeting" | "qa" | "writing" | "chat"
    ) || !matches!(script.split.as_str(), "main" | "heldout")
      || !matches!(script.source.as_str(), "authored" | "adapted" | "public")
      || script.turns.is_empty()
      || script
        .turns
        .iter()
        .any(|t| t.user.trim().is_empty() || t.check.trim().is_empty() || t.cap == 0)
    {
      return Err(
        "Expected task, split, source and nonempty turns with user, check and cap".into(),
      );
    }
    Ok(script)
  }

  fn render(
    &self,
    tokenizer: &Path,
    answers: &[Vec<u32>],
    show_answers: bool,
  ) -> Query<Vec<Rendered>> {
    if show_answers && self.source != "authored" {
      return Err("Only locally authored dialogues may show answer text".into());
    }
    if answers.len() > self.turns.len() {
      return Err("More answers than turns".into());
    }
    for (index, (answer, turn)) in answers.iter().zip(&self.turns).enumerate() {
      if answer.is_empty() || answer.len() > turn.cap {
        return Err(format!("Missing or over-cap answer at turn {}", index + 1));
      }
    }
    let users: Vec<_> = self.turns.iter().map(|t| &t.user).collect();
    let request = json!({"users":users, "answers":answers, "show_answers":show_answers});
    let turns: Vec<Rendered> = tokenize_at(tokenizer, request, self.checkout.as_deref())?;
    let invalid = turns.last().is_some_and(|turn| turn.invalid.is_some());
    if (invalid && turns.len() != answers.len())
      || (!invalid && turns.len() != self.turns.len())
      || turns.iter().enumerate().any(|(i, t)| {
        t.prompt.is_some() != (i <= answers.len())
          || t
            .prompt
            .as_ref()
            .is_some_and(|p| p.is_empty() || p.len() != t.base_tokens)
      })
    {
      return Err("Incomplete tokenizer response".into());
    }
    Ok(turns)
  }
}

pub(super) fn tokenize<T: DeserializeOwned>(
  tokenizer: &Path,
  request: serde_json::Value,
) -> Query<T> {
  tokenize_at(tokenizer, request, None)
}

fn tokenize_at<T: DeserializeOwned>(
  tokenizer: &Path,
  request: serde_json::Value,
  checkout: Option<&Path>,
) -> Query<T> {
  let mut command = Command::new("python3");
  if std::env::var_os("SPECFERRY_TOKENIZER_LIB").is_none() {
    if let Some(root) = checkout
      .map(Path::to_owned)
      .or_else(|| crate::common::locate(None).ok())
    {
      let settings =
        crate::config::settings(&root).map_err(|_| "Invalid local project settings")?;
      if let Some(dir) = settings
        .get("benchmark")
        .and_then(|v| v.get("tokenizer-lib"))
      {
        let dir = Path::new(dir.as_str().ok_or("Expected a tokenizer-lib directory")?);
        let library = root.join(dir).canonicalize().map_err(error)?;
        if !dir.is_relative() || library == root || !library.starts_with(&root) || !library.is_dir()
        {
          return Err("Expected a project-relative tokenizer-lib directory".into());
        }
        command.env("SPECFERRY_TOKENIZER_LIB", library);
      }
    }
  }
  let mut child = command
    .args(["-I", "-B", "-c", include_str!("qwen35_template.py")])
    .arg(tokenizer)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .spawn()
    .map_err(error)?;
  let input = child.stdin.take().expect("piped tokenizer input");
  let sent = serde_json::to_writer(input, &request);
  let output = child.wait_with_output().map_err(error)?;
  if !output.status.success() {
    let cause = match output.status.code() {
      Some(2) => "Python needs tokenizers and Jinja2 from requirements-reference.txt",
      Some(3) => "Missing or mismatched Qwen3.5-9B tokenizer or chat template",
      Some(4) => "Invalid dialogue text, empty answer, control token or incomplete UTF-8",
      _ => "Failed to tokenize dialogue",
    };
    return Err(cause.into());
  }
  sent.map_err(error)?;
  serde_json::from_slice(&output.stdout).map_err(|_| "Invalid tokenizer response".into())
}

impl Dialogue {
  pub(crate) fn preview(&self, tokenizer: &Path) -> Query<Vec<(usize, usize)>> {
    let rows = self.render(tokenizer, &[], false)?;
    Ok(
      rows
        .iter()
        .zip(&self.turns)
        .map(|(r, t)| (r.base_tokens, t.cap))
        .collect(),
    )
  }

  /// Re-render the frozen dialogue. Admission belongs to the scheduler.
  pub(crate) fn prompt(&self, tokenizer: &Path, answers: &[Vec<u32>]) -> Query<Vec<u32>> {
    let mut turns = self.render(tokenizer, answers, false)?;
    if let Some(issue) = turns.last().and_then(|t| t.invalid.as_deref()) {
      return Err(format!("Unusable answer at turn {} ({issue})", turns.len()));
    }
    turns
      .get_mut(answers.len())
      .and_then(|turn| turn.prompt.take())
      .ok_or_else(|| "No unanswered dialogue turn".into())
  }
}

fn save_prompt(path: &Path, ids: &[u32]) -> Query<()> {
  let mut file = OpenOptions::new()
    .write(true)
    .create_new(true)
    .mode(0o600)
    .open(path)
    .map_err(error)?;
  let line = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
  writeln!(file, "{line}").map_err(error)?;
  file.sync_all().map_err(error)
}

/// Count only continuous matches. A predicted final token has not been consumed yet.
fn common_prefix(old: &[u32], answer: &[u32], next: &[u32]) -> (usize, usize) {
  let shared = old
    .iter()
    .chain(answer)
    .zip(next)
    .take_while(|(a, b)| a == b)
    .count();
  let consumed = old.len() + answer.len().saturating_sub(1);
  (shared, consumed)
}

fn summarize(
  script: &Dialogue,
  turns: &[Rendered],
  answers: &[Vec<u32>],
  capacity: usize,
  width: usize,
  tail: usize,
) -> Query<Report> {
  let mut report = Report::new(&[
    "turn",
    "state",
    "user_tokens",
    "input",
    "prefix",
    "new",
    "recompute",
    "padding",
    "reused",
    "actual_rows",
    "cap",
    "budget",
    "remaining",
    "output",
    "stop",
    "ttft_s",
    "first_decode_s",
    "wall_s",
    "characters",
    "check",
  ]);
  let mut pending = 0usize;
  for (index, (spec, turn)) in script.turns.iter().zip(turns).enumerate() {
    let number = index + 1;
    let input = turn.prompt.as_deref();
    let answer = answers.get(index);
    let (prefix, processed) = match (input, index.checked_sub(1)) {
      (Some(ids), Some(i)) => {
        let old = turns[i].prompt.as_deref().ok_or("Missing previous input")?;
        let (shared, consumed) = common_prefix(old, &answers[i], ids);
        (Some(shared), Some(consumed))
      }
      (Some(_), None) => (Some(0), Some(0)),
      _ => (None, None),
    };
    let budget = turn
      .base_tokens
      .checked_add(pending)
      .and_then(|n| n.checked_add(spec.cap))
      .filter(|&n| n <= capacity)
      .ok_or_else(|| format!("Turn {number} input and output budget exceed capacity {capacity}"))?;
    let mut padding = None;
    let mut blocks = None;
    let mut single = None;
    if let Some(ids) = input {
      let plan = PromptPlan::new(ids.len(), width, tail, capacity)
        .map_err(|err| format!("Turn {number}: {err}"))?;
      let (mut pad, mut wide, mut m1) = (0usize, 0usize, 0usize);
      for (_, chunk, is_wide) in plan.chunks(0, ids) {
        if is_wide {
          pad += width - chunk.len();
          wide += 1;
        } else {
          m1 += chunk.len();
        }
      }
      (padding, blocks, single) = (Some(pad), Some(wide), Some(m1));
    }
    let state = match (answer, input) {
      (Some(_), _) => "answered",
      (None, Some(_)) => "next",
      (None, None) => "estimate",
    };
    let stop = answer.and_then(|ids| {
      if ids.last().is_some_and(|id| STOP_IDS.contains(id)) {
        Some("eos")
      } else if ids.len() == spec.cap {
        Some("max_new_tokens")
      } else {
        None
      }
    });
    let length = input.map(<[u32]>::len);
    let eligible = prefix.zip(processed).map(|(p, n)| p.min(n));
    let check = if let Some(issue) = &turn.invalid {
      report
        .errors
        .push(format!("Unusable answer at turn {number} ({issue})"));
      "failed"
    } else if answer.is_none() {
      "pending"
    } else if turn.repeated == Some(true) {
      "review_repetition"
    } else {
      "review"
    };
    report.rows.push(json!({
      "turn": number, "state": state, "user_tokens": turn.user_tokens, "input": length,
      "prefix": prefix, "processed_before": processed, "processed_prefix": eligible,
      "new": length.zip(eligible).map(|(n, p)| n - p),
      "history_edited": prefix.zip(processed).map(|(p,n)| index > 0 && p <= n),
      "recompute": length, "wide_blocks": blocks, "single_rows": single, "padding": padding,
      "planned_rows": length.zip(padding).map(|(n, p)| n + p),
      "actual_rows": null, "reused": null, "cap": spec.cap, "budget": budget,
      "remaining": capacity - budget, "output": answer.map(Vec::len), "stop": stop,
      "check":check, "characters":turn.characters, "repeated":turn.repeated,
      "text_error":turn.invalid,
    }));
    if answer.is_none() {
      pending += spec.cap;
    }
  }
  for i in turns.len()..script.turns.len() {
    report.rows.push(json!({
      "turn":i+1, "state":"skipped", "check":"missing_answer", "depends_on":turns.len(),
    }));
  }
  report.summary = json!({
    "offline":true, "task":script.task, "split":script.split, "source":script.source,
    "checkpoint": CHECKPOINT, "thinking":false, "greedy":true, "stop_ids":STOP_IDS,
    "turns":script.turns.len(), "answers":answers.len(), "capacity":capacity,
    "width":width, "m1_tail_only":tail, "mode":"recompute",
    "recheck_after_answers":answers.len()+1 < turns.len(),
  });
  Ok(report)
}

impl Options {
  pub(super) fn report(
    &self,
    path: &Path,
    capacity: usize,
    width: usize,
    tail: usize,
  ) -> Query<Report> {
    let tokenizer = self.tokenizer.as_deref().ok_or("Missing checkpoint")?;
    let dialogue = Dialogue::read(path)?;
    let (answers, records) = self
      .answers
      .as_deref()
      .map(evidence::read)
      .transpose()?
      .unwrap_or_default();
    let turns = dialogue.render(tokenizer, &answers, self.show_answers)?;
    let mut report = summarize(&dialogue, &turns, &answers, capacity, width, tail)?;
    if !records.is_empty() {
      evidence::validate(&records, &turns, &answers, width, &mut report)?;
    }
    if self.show_answers {
      report.extend_columns(&["question", "answer", "rubric"]);
      for (i, turn) in turns.iter().take(answers.len()).enumerate() {
        report.rows[i]["question"] = json!(dialogue.turns[i].user);
        report.rows[i]["answer"] = json!(turn.answer);
        report.rows[i]["rubric"] = json!(dialogue.turns[i].check);
      }
    }
    report.omit_absent_columns();
    if !report.errors.is_empty() {
      return Ok(report);
    }
    if let Some(path) = &self.export_input {
      let ids = turns
        .get(answers.len())
        .and_then(|t| t.prompt.as_ref())
        .ok_or("No unanswered dialogue turn")?;
      save_prompt(path, ids)?;
      report.summary["exported_turn"] = json!(answers.len() + 1);
    }
    Ok(report)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn fixture(name: &str) -> Dialogue {
    let file = format!("../config/workloads/{name}.toml");
    Dialogue::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap()
  }

  fn turn(ids: &[u32]) -> Rendered {
    Rendered {
      prompt: Some(ids.to_vec()),
      user_tokens: 1,
      base_tokens: ids.len(),
      ..Default::default()
    }
  }

  #[test]
  fn all_scripts_have_independent_prompts_and_complete_rubrics() {
    for (task, count) in [("rewrite", 2), ("meeting", 3), ("qa", 4), ("writing", 3)] {
      let main = fixture(task);
      let heldout = fixture(&format!("{task}-heldout"));
      assert_eq!(main.split, "main");
      assert_eq!(heldout.split, "heldout");
      for d in [&main, &heldout] {
        assert_eq!(d.task, task);
        assert_eq!(d.turns.len(), count);
      }
      for (a, b) in main.turns.iter().zip(&heldout.turns) {
        assert_ne!(a.user, b.user);
        assert_ne!(a.check, b.check);
        assert_eq!(a.cap, b.cap);
      }
    }
  }

  #[test]
  fn edited_history_does_not_imply_state_reuse() {
    let script = fixture("rewrite");
    let prompts = [turn(&[8, 5, 6]), turn(&[8, 4, 6, 2, 9])];
    let answers = [vec![2, STOP_IDS[0]]];
    let report = summarize(&script, &prompts, &answers, 68, 4, 1).unwrap();
    let row = &report.rows[1];
    assert_eq!(report.rows[0]["stop"], "eos");
    assert_eq!(row["processed_before"], 4);
    assert_eq!(row["history_edited"], true);
    assert_eq!(row["prefix"], 1);
    assert_eq!(row["new"], 4);
    assert_eq!(row["recompute"], 5);
    assert_eq!(row["single_rows"], 1);
    assert_eq!(row["padding"], 0);
    assert!(row["reused"].is_null() && row["actual_rows"].is_null());
    let output = serde_json::to_string(&report.rows).unwrap();
    assert!(!output.contains(script.turns[0].user.lines().next().unwrap()));
    assert!(!output.contains(&script.turns[0].check));
  }

  #[test]
  fn unconsumed_final_token_must_still_be_processed() {
    let script = fixture("rewrite");
    let prompts = [turn(&[1]), turn(&[1, 2, 3])];
    let report = summarize(&script, &prompts, &[vec![2]], 128, 4, 0).unwrap();
    let row = &report.rows[1];
    assert_eq!(row["prefix"], 2);
    assert_eq!(row["processed_prefix"], 1);
    assert_eq!(row["new"], 2);
    assert_eq!(row["padding"], 1);
    assert!(report.rows[0]["stop"].is_null());
  }

  #[test]
  fn pending_history_reserves_caps_without_inventing_input() {
    let script = fixture("rewrite");
    let pending = Rendered {
      base_tokens: 10,
      prompt: None,
      user_tokens: 3,
      ..Default::default()
    };
    let prompts = [turn(&[5]), pending];
    let report = summarize(&script, &prompts, &[], 122, 4, 0).unwrap();
    let row = &report.rows[1];
    for field in ["input", "prefix", "new", "padding", "reused", "actual_rows"] {
      assert!(row[field].is_null(), "{field}");
    }
    assert_eq!(row["budget"], 122);
    assert_eq!(row["remaining"], 0);
    assert!(summarize(&script, &prompts, &[], 121, 4, 0).is_err());
    assert!(summarize(&script, &prompts, &[], 122, 4, 4).is_err());
  }

  #[test]
  fn empty_generation_fails_only_its_chain_and_never_supplies_a_prompt() {
    let script = fixture("rewrite");
    let mut first = turn(&[5]);
    first.invalid = Some("empty".into());
    let report = summarize(&script, &[first], &[vec![STOP_IDS[0]]], 128, 4, 0).unwrap();
    assert_eq!(report.rows[0]["check"], "failed");
    assert_eq!(report.rows[1]["state"], "skipped");
    assert!(report.rows[1]["input"].is_null());
    assert_eq!(report.errors.len(), 1);
  }

  #[test]
  fn never_echo_imported_or_adapted_content() {
    let mut script = fixture("qa");
    for source in ["public", "adapted"] {
      script.source = source.into();
      let error = script.render(Path::new("."), &[], true).err().unwrap();
      assert_eq!(
        error,
        "Only locally authored dialogues may show answer text"
      );
    }
  }
}
