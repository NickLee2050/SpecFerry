//! Bind each optional generation record to its full reconstructed prompt.
use super::{error, fs, Path, Query, Rendered, Report, STOP_IDS};
use serde::Deserialize;
use serde_json::json;
use specferry_inference::metrics::decode_rate;

#[derive(Deserialize)]
pub(super) struct Record {
  input_ids: Vec<u32>,
  ids: Vec<u32>,
  cap: usize,
  stop: String,
  width: usize,
  history_status: Option<String>,
  checkpoint_rows: Option<usize>,
  checkpoint_save_s: Option<f64>,
  checkpoint_restore_s: Option<f64>,
  reused_tokens: Option<usize>,
  new_prefill_tokens: Option<usize>,
  padded_rows: Option<usize>,
  ttft_s: Option<f64>,
  #[serde(alias = "second_token_wait_s")]
  first_decode_s: Option<f64>,
  wall_s: Option<f64>,
}

type Answers = (Vec<Vec<u32>>, Vec<Record>);

pub(super) fn read(path: &Path) -> Query<Answers> {
  parse(&fs::read_to_string(path).map_err(error)?)
}

fn parse(source: &str) -> Query<Answers> {
  let structured = source.trim_start().starts_with('{');
  let mut answers = vec![];
  let mut records = vec![];
  for (i, line) in source.lines().enumerate() {
    let invalid = || format!("Invalid answer record at turn {}", i + 1);
    let ids = if structured {
      let mut record: Record = serde_json::from_str(line).map_err(|_| invalid())?;
      let ids = std::mem::take(&mut record.ids);
      records.push(record);
      ids
    } else {
      line
        .split_whitespace()
        .map(|item| item.parse().map_err(|_| invalid()))
        .collect::<Query<_>>()?
    };
    if ids.is_empty() {
      return Err(invalid());
    }
    answers.push(ids);
  }
  if answers.is_empty() {
    return Err("Expected at least one answer".into());
  }
  Ok((answers, records))
}

impl Record {
  // checkpoint_rows is the point left after this turn. A restore must use the
  // preceding turn's point, which may differ from the one subsequently saved.
  fn checkpoint_valid(&self, previous: Option<&Self>, prefix: usize) -> bool {
    let restored = self.history_status.as_deref() == Some("checkpoint");
    let restore_s = self.checkpoint_restore_s.unwrap_or_default();
    let save_s = self.checkpoint_save_s.unwrap_or_default();
    if restore_s < 0.0 || save_s < 0.0 || restored != (restore_s > 0.0) {
      return false;
    }
    let current = self.checkpoint_rows.unwrap_or_default();
    if current == 0 {
      return !restored && save_s == 0.0;
    }
    if self.width == 0 || current >= self.input_ids.len() || current % self.width != 0 {
      return false;
    }
    // A saved point can survive a short continuation without a second copy.
    let prior = previous.and_then(|p| p.checkpoint_rows).unwrap_or_default();
    let reused = self.reused_tokens.unwrap_or_default();
    if restored
      && (prior == 0
        || prior != reused
        || prior > prefix
        || reused >= self.input_ids.len()
        || self.new_prefill_tokens != Some(self.input_ids.len() - reused))
    {
      return false;
    }
    if save_s > 0.0 {
      current > reused && current == (self.input_ids.len() - 1) / self.width * self.width
    } else {
      prior == current && current <= reused && current <= prefix
    }
  }

  fn times_valid(&self, count: usize) -> bool {
    let (ttft, wall) = (self.ttft_s, self.wall_s);
    if ttft.is_some_and(|v| v <= 0.0)
      || wall.is_some_and(|v| v <= 0.0)
      || self.first_decode_s.is_some_and(|v| count == 1 || v < 0.0)
    {
      return false;
    }
    if let Some((t, w)) = ttft.zip(wall) {
      if t > w || (count > 1 && t == w) {
        return false;
      }
      // The executor writes individual times rounded to microseconds.
      if self.first_decode_s.is_some_and(|v| t + v > w + 1.5e-6) {
        return false;
      }
    }
    true
  }
}

pub(super) fn validate(
  records: &[Record],
  turns: &[Rendered],
  answers: &[Vec<u32>],
  width: usize,
  report: &mut Report,
) -> Query<()> {
  for (i, record) in records.iter().enumerate() {
    let number = i + 1;
    let row = &mut report.rows[i];
    let prompt = turns[i].prompt.as_deref().ok_or("Missing rendered input")?;
    if prompt != record.input_ids {
      let position = prompt
        .iter()
        .zip(&record.input_ids)
        .take_while(|(a, b)| a == b)
        .count();
      return Err(format!(
        "Input mismatch at turn {number}, zero-based position {position}"
      ));
    }
    let count = answers[i].len();
    let eos = answers[i].last().is_some_and(|id| STOP_IDS.contains(id));
    let stop_ok = match record.stop.as_str() {
      "eos" => eos,
      "max_new_tokens" => !eos && count == record.cap,
      _ => false,
    };
    let cap = row["cap"].as_u64().ok_or("Missing planned cap")? as usize;
    if !stop_ok
      || record.cap > cap
      || record.cap < count
      || record.width != width
      || !record.times_valid(count)
    {
      return Err(format!(
        "Invalid limit, stop, graph width or timing at turn {number}"
      ));
    }
    let reused = record.reused_tokens;
    let new = record.new_prefill_tokens;
    let prefix = row["processed_prefix"]
      .as_u64()
      .ok_or("Missing processed prefix")? as usize;
    if !record.checkpoint_valid(i.checked_sub(1).map(|j| &records[j]), prefix) {
      return Err(format!("Inconsistent history checkpoint at turn {number}"));
    }
    let restored = record.history_status.as_deref() == Some("checkpoint");
    let limit = if row["history_edited"] == true && !restored {
      0
    } else {
      prefix
    };
    let padding = record.padded_rows;
    if reused.is_some_and(|v| v > limit)
      || new.is_some_and(|n| n == 0 || n > prompt.len() || n < prompt.len() - limit)
      || reused
        .zip(new)
        .is_some_and(|(p, n)| p.checked_add(n) != Some(prompt.len()))
      || padding.is_some_and(|p| p >= width)
    {
      return Err(format!(
        "Inconsistent history or row count at turn {number}"
      ));
    }
    let elapsed = record.ttft_s.zip(record.wall_s);
    row["executed_cap"] = json!(record.cap);
    row["stop"] = json!(record.stop);
    row["reused"] = json!(reused);
    if let Some(status) = &record.history_status {
      row["history_status"] = json!(status);
    }
    if let Some(saved) = record.checkpoint_rows {
      row["checkpoint_rows"] = json!(saved);
      row["checkpoint_save_s"] = json!(record.checkpoint_save_s);
      row["checkpoint_restore_s"] = json!(record.checkpoint_restore_s);
    }
    row["new_prefill_tokens"] = json!(new);
    row["padded_rows"] = json!(padding);
    row["actual_rows"] = json!(new.zip(padding).map(|(n, p)| n + p));
    row["ttft_s"] = json!(record.ttft_s);
    row["first_decode_s"] = json!(record.first_decode_s);
    row["wall_s"] = json!(record.wall_s);
    row["decode_s"] = json!(elapsed.filter(|_| count > 1).map(|(t, w)| w - t));
    if row["check"] != "failed" {
      row["post_first_tok_s"] = json!(elapsed.and_then(|(t, w)| decode_rate(count, t, w)));
      row["output_tok_s"] = json!(record.wall_s.map(|v| count as f64 / v));
    }
  }
  report.summary["matched_inputs"] = json!(records.len());
  let restores = records
    .iter()
    .filter(|r| r.history_status.as_deref() == Some("checkpoint"))
    .count();
  if restores > 0 {
    report.summary["checkpoint_restores"] = json!(restores);
    report.extend_columns(&["history_status", "checkpoint_rows"]);
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::workflow::requests::dialogue::{summarize, Dialogue, Turn};
  use serde_json::Value;

  fn fixture() -> Value {
    json!({
      "input_ids":[20, 11], "ids":[77, 248046], "width":4, "cap":3, "stop":"eos",
      "ttft_s":1.0, "wall_s":1.5, "first_decode_s":0.5, "reused_tokens":0,
      "new_prefill_tokens":2, "padded_rows":2,
    })
  }

  fn inspect(sample: Value) -> Query<Value> {
    let (answers, records) = parse(&sample.to_string())?;
    let sample = Dialogue {
      checkout: None,
      task: "chat".into(),
      split: "heldout".into(),
      source: "authored".into(),
      turns: vec![Turn {
        user: "Hi".into(),
        cap: 4,
        check: "Greeting".into(),
      }],
    };
    let turns = [Rendered {
      prompt: Some(vec![20, 11]),
      user_tokens: 1,
      base_tokens: 2,
      ..Default::default()
    }];
    let mut result = summarize(&sample, &turns, &answers, 8, 4, 0)?;
    validate(&records, &turns, &answers, 4, &mut result)?;
    Ok(result.rows.remove(0))
  }

  #[test]
  fn bind_measurements_to_complete_input_without_echoing_ids() {
    let row = inspect(fixture()).unwrap();
    assert_eq!(row["actual_rows"], 4);
    assert_eq!(row["executed_cap"], 3);
    assert_eq!(row["post_first_tok_s"], 2.0);
    assert!(row.get("ids").is_none());
    assert!(row.get("input_ids").is_none());
    for (key, value) in [
      ("input_ids", json!([20, 12])),
      ("stop", json!("max_new_tokens")),
      ("cap", json!(5)),
      ("new_prefill_tokens", json!(1)),
      ("reused_tokens", json!(1)),
      ("padded_rows", json!(4)),
      ("wall_s", json!(0.5)),
      ("first_decode_s", json!(0.8)),
    ] {
      let mut bad = fixture();
      bad[key] = value;
      assert!(inspect(bad).is_err(), "{key}");
    }
  }

  #[test]
  fn edited_history_requires_the_exact_previously_saved_prefix() {
    let mut samples = [fixture(), fixture()];
    let previous = &mut samples[0];
    previous["input_ids"] = json!([1, 2, 3, 4, 9, 10]);
    previous["new_prefill_tokens"] = json!(6);
    previous["checkpoint_rows"] = json!(4);
    previous["checkpoint_save_s"] = json!(0.002);
    let current = &mut samples[1];
    current["input_ids"] = json!([1, 2, 3, 4, 11, 12]);
    current["history_status"] = json!("checkpoint");
    current["reused_tokens"] = json!(4);
    current["checkpoint_rows"] = json!(4);
    current["checkpoint_restore_s"] = json!(0.001);
    let inspect = |samples: &[Value; 2]| -> Query<Value> {
      let text = format!("{}\n{}", samples[0], samples[1]);
      let (answers, records) = parse(&text)?;
      let script = Dialogue {
        checkout: None,
        task: "chat".into(),
        split: "heldout".into(),
        source: "authored".into(),
        turns: (0..2)
          .map(|_| Turn {
            user: "Hello".into(),
            cap: 4,
            check: "Greeting".into(),
          })
          .collect(),
      };
      let turns = samples.each_ref().map(|sample| Rendered {
        prompt: serde_json::from_value(sample["input_ids"].clone()).unwrap(),
        base_tokens: 6,
        ..Default::default()
      });
      let mut result = summarize(&script, &turns, &answers, 16, 4, 0)?;
      validate(&records, &turns, &answers, 4, &mut result)?;
      Ok(result.rows.remove(1))
    };
    let row = inspect(&samples).unwrap();
    assert_eq!(row["history_edited"], true);
    assert_eq!(row["reused"], 4);
    for (i, key, value) in [
      (0, "checkpoint_save_s", json!(0)),
      (0, "checkpoint_rows", json!(3)),
      (1, "input_ids", json!([1, 2, 3, 5, 11, 12])),
      (1, "history_status", json!("retained")),
      (1, "checkpoint_restore_s", Value::Null),
      (1, "reused_tokens", json!(3)),
      (1, "new_prefill_tokens", Value::Null),
    ] {
      let mut invalid = samples.clone();
      invalid[i][key] = value;
      assert!(inspect(&invalid).is_err(), "{key}");
    }
    samples[1]["input_ids"] = json!([1, 2, 3, 4, 11, 12, 13, 14, 15]);
    samples[1]["new_prefill_tokens"] = json!(5);
    samples[1]["checkpoint_rows"] = json!(8);
    samples[1]["checkpoint_save_s"] = json!(0.003);
    let row = inspect(&samples).unwrap();
    assert_eq!(row["reused"], 4);
    assert_eq!(row["checkpoint_rows"], 8);
  }

  #[test]
  fn single_output_and_missing_history_keep_unknown_metrics() {
    let row = inspect(json!({
      "input_ids":[20, 11], "ids":[7], "cap":1, "width":4, "stop":"max_new_tokens",
      "ttft_s":1.0, "wall_s":1.0, "first_decode_s":null,
    }))
    .unwrap();
    for key in [
      "actual_rows",
      "reused",
      "new_prefill_tokens",
      "decode_s",
      "post_first_tok_s",
    ] {
      assert!(row[key].is_null(), "{key}");
    }
    assert!(parse("1 2\n{}").is_err());
    assert!(parse("1 2\n\n").is_err());
    assert!(parse("").is_err());
  }
}
