//! Conversation-level summaries. No messages, token IDs, user IDs or block IDs in reports.
use super::{
  checkpoint::{trim, CHECKPOINT},
  error, File, Path, Query, Report, TextTokenizer,
};
use regex::Regex;
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use specferry_inference::metrics::forecast;
use std::{
  collections::{BTreeMap, HashMap, HashSet},
  io::{BufRead, BufReader},
};

#[derive(Deserialize)]
struct Length {
  input: usize,
  output: usize,
  /// None on first turns. Trace A supplies a lower bound in whole blocks only.
  prefix: Option<usize>,
}

fn read<T: DeserializeOwned>(path: &Path) -> Query<Vec<T>> {
  let rows = BufReader::new(File::open(path).map_err(error)?)
    .lines()
    .enumerate()
    .map(|(i, line)| {
      serde_json::from_str(&line.map_err(error)?)
        .map_err(|_| format!("Invalid sample record at line {}", i + 1))
    })
    .collect::<Query<Vec<T>>>()?;
  if rows.is_empty() {
    return Err("Empty public sample".into());
  }
  Ok(rows)
}

fn report(rate: Option<f64>) -> Query<Report> {
  if rate.is_some_and(|v| !v.is_finite() || v <= 0.0) {
    return Err("Use a finite positive Decode rate".into());
  }
  Ok(Report::new(&[
    "group",
    "sessions",
    "turns",
    "input",
    "adjacent",
    "prefix",
    "remaining_input",
    "output",
    "over_c512",
    "over_c2048",
    "over_60s",
  ]))
}

// Each dialogue contributes one median, regardless of its number of turns.
fn quartiles(mut data: Vec<usize>) -> Option<[usize; 3]> {
  if data.is_empty() {
    return None;
  }
  data.sort_unstable();
  Some([1, 2, 3].map(|i| data[(data.len() - 1) * i / 4]))
}

// Preserve within-turn correlations. Each multi-turn session contributes total weight one.
fn joint<'a>(sessions: impl Iterator<Item = &'a Vec<Length>>) -> Vec<Value> {
  let bucket = |n| match n {
    0..=128 => 0,
    129..=512 => 1,
    513..=2048 => 2,
    _ => 3,
  };
  let mut groups = BTreeMap::new();
  for turns in sessions {
    for turn in turns.iter().skip(1) {
      if let Some(prefix) = turn.prefix {
        let key = (
          bucket(prefix),
          bucket(turn.input - prefix),
          bucket(turn.output),
        );
        *groups.entry(key).or_insert(0.0) += 1.0 / (turns.len() - 1) as f64;
      }
    }
  }
  groups
    .into_iter()
    .map(
      |((p, n, y), weight)| json!({"prefix":p, "remaining_input":n, "output":y, "sessions":weight}),
    )
    .collect()
}

fn summary<'a>(
  group: &str,
  sessions: impl Iterator<Item = &'a Vec<Length>>,
  rate: Option<f64>,
) -> Value {
  let mut counts = Vec::new();
  let mut inputs = Vec::new();
  let mut outputs = Vec::new();
  let mut prefixes = Vec::new();
  let mut remaining = Vec::new();
  let (mut over512, mut over2048, mut deferred) = (0, 0, 0);
  for turns in sessions {
    let median = |f: fn(&Length) -> Option<usize>| {
      quartiles(turns.iter().filter_map(f).collect()).map(|q| q[1])
    };
    counts.push(turns.len());
    inputs.extend(median(|t| Some(t.input)));
    outputs.extend(median(|t| Some(t.output)));
    prefixes.extend(median(|t| t.prefix));
    remaining.extend(median(|t| t.prefix.map(|p| t.input - p)));
    let over = |cap| turns.iter().any(|t| t.input.saturating_add(t.output) > cap);
    over512 += usize::from(over(512));
    over2048 += usize::from(over(2048));
    if let Some(rate) = rate {
      let slow = |t: &Length| t.output > 1 && forecast(t.output, rate) > 60.0;
      deferred += usize::from(turns.iter().any(slow));
    }
  }
  let n = counts.len();
  let share = |count| (n != 0).then(|| count as f64 / n as f64);
  json!({
    "group":group, "sessions":n, "turns":quartiles(counts), "input":quartiles(inputs),
    "adjacent":prefixes.len(), "prefix":quartiles(prefixes),
    "remaining_input":quartiles(remaining), "output":quartiles(outputs),
    "over_c512":over512, "over_c2048":over2048, "over_60s":rate.map(|_| deferred),
    "share_over_c512":share(over512), "share_over_c2048":share(over2048),
    "share_over_60s":rate.and_then(|_| share(deferred)),
  })
}

#[derive(Deserialize)]
struct Trace {
  chat_id: i64,
  parent_chat_id: i64,
  turn: usize,
  #[serde(rename = "type")]
  kind: String,
  input_length: usize,
  output_length: usize,
  hash_ids: Vec<u64>,
}

impl Trace {
  fn length(&self, previous: Option<&Trace>) -> Length {
    let prefix = previous.map(|parent| {
      let complete = self.input_length.min(parent.input_length) / 16;
      self
        .hash_ids
        .iter()
        .zip(&parent.hash_ids)
        .take(complete)
        .take_while(|(left, right)| left == right)
        .count()
        * 16
    });
    Length {
      input: self.input_length,
      output: self.output_length,
      prefix,
    }
  }
}

pub(super) fn trace_a(path: &Path, rate: Option<f64>) -> Query<Report> {
  summarize_trace(read::<Trace>(path)?, rate)
}

fn summarize_trace(rows: Vec<Trace>, rate: Option<f64>) -> Query<Report> {
  let mut out = report(rate)?;
  let mut ids = HashSet::new();
  let mut duplicate = HashSet::new();
  let mut children: HashMap<i64, Vec<&Trace>> = HashMap::new();
  for row in &rows {
    if !ids.insert(row.chat_id) {
      duplicate.insert(row.chat_id);
    }
    children.entry(row.parent_chat_id).or_default().push(row);
  }
  let mut all = Vec::new();
  let mut text = Vec::new();
  let mut reached = HashSet::new();
  let (mut branches, mut invalid) = (0, 0);
  let roots = rows.iter().filter(|r| r.parent_chat_id == -1);
  'session: for root in roots {
    let mut chain = Vec::new();
    let mut only_text = true;
    let mut prev = None;
    let mut row = root;
    loop {
      if row.chat_id < 0
        || duplicate.contains(&row.chat_id)
        || row.turn != chain.len() + 1
        || row.input_length == 0
        || row.hash_ids.len() != row.input_length.div_ceil(16)
      {
        invalid += 1;
        continue 'session;
      }
      reached.insert(row.chat_id);
      only_text &= row.kind == "text";
      chain.push(row.length(prev));
      match children.get(&row.chat_id).map(Vec::as_slice) {
        None => break,
        Some([child]) => {
          prev = Some(row);
          row = child;
        }
        _ => {
          branches += 1;
          continue 'session;
        }
      }
    }
    if only_text {
      text.push(all.len());
    }
    all.push(chain);
  }
  let selected = text.iter().map(|&i| &all[i]);
  out.rows.push(summary("linear", all.iter(), rate));
  out.rows.push(summary("text", selected.clone(), rate));
  let distribution = joint(selected.clone());
  out.rows.push(summary(
    "text_multi",
    selected.filter(|t| t.len() > 1),
    rate,
  ));
  out.rows[2]["joint"] = json!(distribution);
  let missing = rows
    .iter()
    .filter(|r| r.parent_chat_id != -1 && !ids.contains(&r.parent_chat_id))
    .count();
  out.summary = json!({
    "source":"bailian_trace_a", "records":rows.len(), "missing_parent":missing,
    "duplicate_ids":duplicate.len(), "branches":branches, "invalid_chains":invalid,
    "unvisited_records":rows.len()-reached.len(), "block_size":16, "partial_block":"unknown",
    "prefix_bound":"lower", "remaining_bound":"upper", "session_end":"unobserved",
    "joint_bin_upper":[128,512,2048,null],
    "quantiles":"p25,p50,p75", "offline":true, "estimate_rate":rate,
  });
  Ok(out)
}

// Deserialize only fields needed for content checks, de-duplication and tokenization.
#[derive(Deserialize)]
struct Conversation {
  language: String,
  turn: usize,
  toxic: bool,
  redacted: bool,
  conversation: Vec<Message>,
}

#[derive(Deserialize)]
struct Message {
  role: String,
  content: String,
  turn_identifier: u64,
  toxic: bool,
  redacted: bool,
}

struct Sample {
  language: String,
  task: String,
  turns: Vec<Length>,
  duplicate: bool,
}

struct Screened {
  sessions: Vec<Sample>,
  excluded: HashMap<String, usize>,
}

fn exclude(row: &Conversation) -> Option<&'static str> {
  use std::sync::LazyLock;
  static SENSITIVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
      r"(?i)@|://|www\.|\d{6,}|\[\s*redacted|<\||</?think>|\b(?:password|ssn|api[_ -]?key|",
      r"address|phone|passport|bank account|sexual|medical|patient|suicide)\b|</?tool_response>|",
      r"密码|住址|身份证|电话|病历|患者|自杀|裸照|色情"
    ))
    .unwrap()
  });
  static ATTACHMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
      r"(?i)附件|看图|上图|下图|上传的|截图|attached|uploaded|this (?:file|image|photo)|",
      r"(?:image|file) (?:above|below)|\.(?:pdf|png|jpg|xlsx|docx)\b"
    ))
    .unwrap()
  });
  if row.toxic || row.redacted {
    return Some("flagged");
  }
  if !matches!(row.language.as_str(), "Chinese" | "English") {
    return Some("language");
  }
  if row.turn == 0 || row.turn.checked_mul(2) != Some(row.conversation.len()) {
    return Some("incomplete");
  }
  let mut seen = HashSet::new();
  for (i, msg) in row.conversation.iter().enumerate() {
    if msg.role != ["user", "assistant"][i % 2] {
      return Some("order");
    }
    if i % 2 == 0
      && (!seen.insert(msg.turn_identifier)
        || msg.turn_identifier != row.conversation[i + 1].turn_identifier)
    {
      return Some("identifier");
    }
    if msg.redacted
      || msg.toxic
      || trim(&msg.content).is_empty()
      || SENSITIVE.is_match(&msg.content)
    {
      return Some("sensitive_or_empty");
    }
    if ATTACHMENT.is_match(&msg.content) {
      return Some("attachment");
    }
  }
  None
}

fn category(turns: usize, question: &str) -> &'static str {
  let text = question.to_lowercase();
  for (n, task, words) in [
    (2, "rewrite", &["改写", "润色", "rewrite", "rephrase"][..]),
    (3, "meeting", &["会议", "纪要", "meeting", "minutes"]),
    (4, "qa", &["根据", "资料", "材料", "based on", "document"]),
    (3, "writing", &["撰写", "写一", "生成", "write", "draft"]),
  ] {
    if turns == n && words.iter().any(|word| text.contains(word)) {
      return task;
    }
  }
  "other"
}

fn measure(tok: &TextTokenizer, messages: &[Message]) -> Query<Vec<Length>> {
  let mut history = Vec::new();
  let mut previous: Option<Vec<u32>> = None;
  let mut lengths = Vec::new();
  for pair in messages.chunks_exact(2) {
    let question = &pair[0].content;
    let answer = &pair[1].content;
    let mut ids = tok.prompt(&history, question)?;
    let output = tok.encode(answer)?;
    let prefix = previous
      .as_ref()
      .map(|old| old.iter().zip(&ids).take_while(|(a, b)| a == b).count());
    lengths.push(Length {
      input: ids.len(),
      output: output.len(),
      prefix,
    });
    ids.extend(output);
    previous = Some(ids);
    history.push((question.as_str(), answer.clone()));
  }
  Ok(lengths)
}

fn screen(tok: &TextTokenizer, rows: &mut [Conversation]) -> Query<Screened> {
  let mut excluded = HashMap::new();
  let mut sessions = Vec::new();
  let mut seen_ids = HashSet::new();
  let mut seen_text = HashSet::new();
  // A shorter snapshot of an existing session must not get another vote.
  rows.sort_by_key(|row| std::cmp::Reverse(row.turn));
  for row in rows {
    if let Some(reason) = exclude(row) {
      *excluded.entry(reason.to_owned()).or_default() += 1;
      continue;
    }
    let messages = &row.conversation;
    let ids: Vec<_> = messages
      .iter()
      .step_by(2)
      .map(|m| m.turn_identifier)
      .collect();
    let texts: Vec<_> = messages.iter().map(|m| m.content.as_str()).collect();
    let duplicate = seen_ids.contains(&ids) || seen_text.contains(&texts);
    for end in 1..=row.turn {
      seen_ids.insert(ids[..end].to_vec());
      seen_text.insert(texts[..2 * end].to_vec());
    }
    sessions.push(Sample {
      language: std::mem::take(&mut row.language),
      task: category(row.turn, texts[0]).into(),
      turns: measure(tok, messages)?,
      duplicate,
    });
  }
  Ok(Screened { excluded, sessions })
}

pub(super) fn wildchat(path: &Path, dir: &Path, rate: Option<f64>) -> Query<Report> {
  let mut out = report(rate)?;
  let mut rows = read::<Conversation>(path)?;
  let result = screen(&TextTokenizer::load(dir)?, &mut rows)?;
  let all = &result.sessions;
  let kept = all.iter().filter(|s| !s.duplicate);
  let selected = kept.clone().map(|s| &s.turns);
  out
    .rows
    .push(summary("screened", all.iter().map(|s| &s.turns), rate));
  out.rows.push(summary("unique", selected.clone(), rate));
  let distribution = joint(selected.clone());
  out
    .rows
    .push(summary("multi", selected.filter(|t| t.len() > 1), rate));
  out.rows[2]["joint"] = json!(distribution);
  for kind in [
    "Chinese", "English", "rewrite", "meeting", "qa", "writing", "other",
  ] {
    let matching = kept
      .clone()
      .filter(|s| s.language == kind || s.task == kind);
    out
      .rows
      .push(summary(kind, matching.map(|s| &s.turns), rate));
  }
  out.summary = json!({
    "source":"allenai/WildChat-1M", "records":rows.len(), "excluded":result.excluded,
    "duplicates":all.len()-kept.count(), "checkpoint":CHECKPOINT,
    "quantiles":"p25,p50,p75", "offline":true, "estimate_rate":rate,
    "output":"visible_tokens", "task_detection":"keyword_candidates",
    "joint_bin_upper":[128,512,2048,null],
  });
  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn trace(id: i64, parent: i64, turn: usize) -> Trace {
    Trace {
      chat_id: id,
      parent_chat_id: parent,
      turn,
      kind: "text".into(),
      input_length: 47,
      output_length: 1,
      hash_ids: vec![11, 12, 13],
    }
  }

  #[test]
  fn trace_matches_only_consecutive_complete_input_blocks() {
    let a = trace(1, -1, 1);
    let mut b = trace(2, 1, 2);
    assert_eq!(b.length(Some(&a)).prefix, Some(32));
    b.hash_ids[1] = 15;
    assert_eq!(b.length(Some(&a)).prefix, Some(16));
    b.hash_ids[0] = 16;
    assert_eq!(b.length(Some(&a)).prefix, Some(0));
    assert!(a.length(None).prefix.is_none());
  }

  #[test]
  fn bad_links_branches_and_non_text_do_not_contribute() {
    let mut image = trace(9, -1, 1);
    image.kind = "image".into();
    let rows = vec![
      trace(1, -1, 1),
      trace(2, 1, 2),
      trace(3, -1, 1),
      trace(4, 3, 2),
      trace(5, 3, 2),
      trace(6, 99, 3),
      trace(7, -1, 1),
      trace(8, 7, 3),
      image,
      trace(10, -1, 1),
      trace(10, -1, 1),
    ];
    let result = summarize_trace(rows, None).unwrap();
    assert_eq!(result.summary["missing_parent"], 1);
    assert_eq!(result.summary["duplicate_ids"], 1);
    assert_eq!(result.summary["branches"], 1);
    assert_eq!(result.rows[0]["sessions"], 2);
    assert_eq!(result.rows[1]["sessions"], 1);
    assert_eq!(result.rows[2]["prefix"], json!([32, 32, 32]));
    assert_eq!(result.rows[2]["remaining_input"], json!([15, 15, 15]));
    assert!(result.rows[2]["over_60s"].is_null());
  }

  #[test]
  fn estimate_counts_sessions_with_any_overrun_and_keeps_equal_weights() {
    let mut b = trace(2, 1, 2);
    b.output_length = 512;
    let rows = vec![
      trace(1, -1, 1),
      b,
      trace(3, 2, 3),
      trace(4, -1, 1),
      trace(5, 4, 2),
    ];
    let result = summarize_trace(rows, Some(2.0)).unwrap();
    let group = &result.rows[2];
    assert_eq!(group["share_over_c512"], 0.5);
    assert_eq!(group["over_60s"], 1);
    assert_eq!(group["over_c2048"], 0);
    let weight = group["joint"]
      .as_array()
      .unwrap()
      .iter()
      .map(|row| row["sessions"].as_f64().unwrap())
      .sum::<f64>();
    assert_eq!(weight, 2.0);
    assert!(report(Some(f64::NAN)).is_err());
  }
}
