//! One native Qwen4 M1 compare invocation runs two conversations on one load.
//! Each input line is an append. The runner inserts its own previous answer.

use super::Request;
use serde_json::{json, Value};
use specferry_inference::metrics::decode_rate;
use std::collections::HashMap;
use std::fs;
use std::io::{Error, Result};
use std::path::Path;

const CAPACITY: usize = 128;
const VOCABULARY: u32 = 248320;
const EOS: [u32; 2] = [248046, 248044];

fn fields(text: &str) -> Result<HashMap<&str, &str>> {
  let mut data = HashMap::new();
  for (key, value) in text
    .split_ascii_whitespace()
    .filter_map(|s| s.split_once('='))
  {
    if (matches!(key, "backend" | "compile_backend" | "execution_backend") && value != "specferry")
      || matches!(key, "session_setup_s" | "diagnostic" | "forced_repeat")
      || key.is_empty()
      || value.is_empty()
      || data.insert(key, value).is_some()
    {
      return Err(Error::other(format!(
        "Unexpected Qwen4 conversation field {key}"
      )));
    }
  }
  Ok(data)
}

fn timing(fields: &HashMap<&str, &str>, key: &str) -> Result<Option<f64>> {
  fields
    .get(key)
    .map(|s| {
      s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or_else(|| Error::other(format!("Invalid conversation {key}")))
    })
    .transpose()
}

fn ids(line: &str) -> Result<Vec<u32>> {
  let ids = line
    .split_ascii_whitespace()
    .map(str::parse)
    .collect::<std::result::Result<Vec<u32>, _>>()
    .map_err(|_| Error::other("Invalid Qwen4 token ID"))?;
  if ids.is_empty() || ids.iter().any(|&id| id >= VOCABULARY) {
    return Err(Error::other("Missing or out-of-range Qwen4 token IDs"));
  }
  Ok(ids)
}

fn blocks(text: &str) -> Result<Vec<&str>> {
  // The current engine prints the second-token delay before the turn header.
  // Historical engines omitted it. Never attach a delay to the preceding turn.
  let mut result = Vec::new();
  let mut offset = 0;
  let mut start = 0;
  let mut pending = None;
  for line in text.split_inclusive('\n') {
    if line.starts_with("conversation=") {
      let end = pending.take().unwrap_or(offset);
      result.push(&text[start..end]);
      start = end;
    } else if pending.is_some() {
      return Err(Error::other("Orphan second-token delay in conversation"));
    } else if line.starts_with("second_token_wait_s=") {
      pending = Some(offset);
    }
    offset += line.len();
  }
  if pending.is_some() {
    return Err(Error::other(
      "Missing conversation after second-token delay",
    ));
  }
  result.push(&text[start..]);
  Ok(result)
}

fn parse(text: &str, prompts: &[Request]) -> Result<Vec<Value>> {
  let parts = blocks(text)?;
  if prompts.len() < 2 || parts.len() != 1 + 2 * prompts.len() {
    return Err(Error::other("Expected one replay and retain sequence"));
  }
  let cap = prompts[0].cap;
  if cap == 0 || prompts.iter().any(|row| row.cap != cap) {
    return Err(Error::other(
      "Conversation turns require a shared positive cap",
    ));
  }
  let lengths = prompts
    .iter()
    .map(|prompt| ids(&prompt.ids).map(|v| v.len()))
    .collect::<Result<Vec<_>>>()?;
  let header = fields(parts[0])?;
  for (key, expected) in [
    ("precision", "W8A16"),
    ("decoder_rows", "device"),
    ("ple_history", "device"),
    ("delta_decode_threads", "4"),
    ("delta_hidden_sync", "ranged"),
    ("attention_inputs", "early"),
    ("attention_commit", "after_handoff"),
    ("adjacent_rows", "2-3,18-19,22-23,38-39"),
    ("attention_kv", "Ranged"),
    ("attention_layers", "10"),
    ("pipeline_stages", "20"),
    ("message_rows", "1"),
    ("core_groups", "5"),
    ("workers_per_card", "5"),
    ("arm", "overlap"),
  ] {
    if header.get(key) != Some(&expected) {
      return Err(Error::other(format!("Wrong Qwen4 conversation {key}")));
    }
  }
  let parse_number = |s: &&str| s.parse::<usize>().ok();
  let declared = header.get("context_capacity").and_then(parse_number);
  let verify = match header.get("conversation_check").copied() {
    Some("on") => true,
    None => false,
    _ => return Err(Error::other("Invalid Qwen4 conversation verification mode")),
  };
  if header.get("input_tokens").and_then(parse_number) != Some(lengths[0])
    || (header.contains_key("context_capacity") && declared != Some(CAPACITY))
    || (header.contains_key("max_new_tokens")
      && header.get("max_new_tokens").and_then(parse_number) != Some(cap as usize))
    || (verify
      && (lengths.len() != 2 || declared.is_none() || !header.contains_key("max_new_tokens")))
  {
    return Err(Error::other("Unexpected Qwen4 conversation configuration"));
  }
  let setup = timing(&header, "prepare_s")?;
  if setup == Some(0.) || (verify && setup.is_none()) {
    return Err(Error::other("Invalid Qwen4 load duration"));
  }
  let mut records = Vec::<Value>::new();
  let mut prefix = 0usize;
  for (index, block) in parts[1..].iter().enumerate() {
    let turn = index % prompts.len();
    let retain = index >= prompts.len();
    let arm = if retain { "retain" } else { "replay" };
    let request = &prompts[turn];
    let bad = || Error::other(format!("Invalid Qwen4 {arm} turn {}", turn + 1));
    let data = fields(block)?;
    let number = |key| data.get(key).and_then(parse_number).ok_or_else(bad);
    let mut output = block.lines().filter_map(|line| line.strip_prefix("ids "));
    let tokens = ids(output.next().ok_or_else(bad)?)?;
    let count = tokens.len();
    let stop = data.get("stop_reason").copied();
    let eos = tokens.last().is_some_and(|id| EOS.contains(id));
    if turn == 0 {
      prefix = 0;
    }
    let input = prefix + lengths[turn];
    let reused = if retain { prefix.saturating_sub(1) } else { 0 };
    if data.get("conversation") != Some(&arm)
      || number("turn")? != turn + 1
      || number("repeat")? != 1
      || number("input_tokens")? != input
      || number("reused_tokens")? != reused
      || number("new_prefill_tokens")? != input - reused
      || number("output_tokens")? != count
      || output.next().is_some()
      || input + cap as usize > CAPACITY
      || count > cap as usize
      || (!eos && count != cap as usize)
      || tokens[..count - 1].iter().any(|id| EOS.contains(id))
      || stop.is_some_and(|s| s != if eos { "eos" } else { "max_new_tokens" })
      || data.get("exit").is_some_and(|v| *v != "0")
    {
      return Err(bad());
    }
    let first = timing(&data, "ttft_s")?.ok_or_else(bad)?;
    let wall = timing(&data, "wall_s")?.ok_or_else(bad)?;
    let reset = timing(&data, "reset_s")?;
    let second = timing(&data, "second_token_wait_s")?;
    let check = timing(&data, "state_check_s")?;
    if verify {
      let state = if retain { "matched" } else { "recorded" };
      if data.get("history_state") != Some(&state)
        || number("committed_rows")? != input + count - 1
        || number("state_payloads")? != 83
        || check.is_none_or(|v| v <= 0.)
        || stop.is_none()
        || reset.is_none()
        || (count > 1 && second.is_none())
      {
        return Err(bad());
      }
    } else if check.is_some() || data.contains_key("history_state") {
      return Err(bad());
    }
    if first <= 0.
      || first > wall
      || (count == 1) != (wall == first)
      || (reused == 0 && reset == Some(0.))
      || second.is_some_and(|v| count == 1 || v <= 0. || v > wall - first + 0.000001)
    {
      return Err(bad());
    }
    let result = json!({"ids":tokens,"stop_reason":stop});
    if retain && records[turn]["result"] != result {
      return Err(Error::other(format!(
        "Qwen4 conversation differs at turn {}",
        turn + 1
      )));
    }
    prefix = input + count;
    records.push(json!({
      "tag": request.tag, "ordinal": request.ordinal, "index": index + 1,
      "scope":"turn", "status":if verify {"measured"} else {"diagnostic"},
      "conversation":arm, "turn":turn + 1,
      "cap": cap, "input":input, "output":count, "result":result,
      "reused_tokens":reused, "new_prefill_tokens":input - reused,
      "appended_tokens":lengths[turn], "state_match":verify.then_some(true), "ids_match":true,
      "history_state":data.get("history_state"), "state_check_s":check,
      "committed_rows":verify.then_some(input+count-1),
      "setup_s":if index==0 {setup} else {None}, "reset_s":reset,
      "ttft_s":first, "wall_s":wall, "second_token_wait_s":second,
      "output_tok_s":count as f64 / wall, "post_first_tok_s":decode_rate(count, first, wall)
    }));
  }
  Ok(records)
}

pub(super) fn measurements(dir: &Path, prompts: &[Request]) -> Result<Vec<Value>> {
  let mut records = parse(&fs::read_to_string(dir.join("stdout.log"))?, prompts)?;
  if records[0]["state_match"] == true {
    // Rebuild both streams from the actual IDs. Equal counts alone cannot
    // establish that the runner consumed the intended prompt.
    let mut tokens = Vec::new();
    for (index, record) in records.iter_mut().enumerate() {
      let turn = index % prompts.len();
      if turn == 0 {
        tokens.clear();
      }
      let arm = if index < prompts.len() {
        "replay"
      } else {
        "retain"
      };
      let state = dir.join("states").join(format!("{arm}-{}", turn + 1));
      let path = state.join("tokens.u32");
      tokens.extend(ids(&prompts[turn].ids)?);
      let input = tokens.len();
      let output = serde_json::from_value::<Vec<u32>>(record["result"]["ids"].clone())?;
      tokens.extend(&output);
      let stop = record["result"]["stop_reason"]
        .as_str()
        .ok_or_else(|| Error::other("Missing Qwen4 conversation stop reason"))?;
      let expected = format!(
        "input_tokens\toutput_tokens\tcommitted_rows\tstop_reason\n{input}\t{}\t{}\t{stop}\n",
        output.len(),
        tokens.len() - 1
      );
      let metadata = fs::symlink_metadata(&path)?;
      if !metadata.is_file()
        || metadata.len() != (tokens.len() * 4) as u64
        || !fs::read(path)?
          .into_iter()
          .eq(tokens.iter().copied().flat_map(u32::to_le_bytes))
        || fs::read_to_string(state.join("state.tsv"))? != expected
      {
        return Err(Error::other(format!(
          "Qwen4 {arm} turn {} disagrees with the recorded conversation",
          turn + 1
        )));
      }
      record["input_ids_match"] = json!(true);
    }
  }
  Ok(records)
}

#[cfg(test)]
mod tests {
  use super::*;

  const HEADER: &str = "context_capacity=128 max_new_tokens=2\n\
    decoder_rows=device ple_history=device delta_decode_threads=4 delta_hidden_sync=ranged\n\
    attention_inputs=early attention_commit=after_handoff adjacent_rows=2-3,18-19,22-23,38-39\n\
    precision=W8A16 input_tokens=3 prepare_s=180\nattention_kv=Ranged attention_layers=10\n\
    pipeline_stages=20 message_rows=1\ncore_groups=5 workers_per_card=5\narm=overlap\n";

  fn example() -> (Vec<Request>, String) {
    let prompts = ["1 2 3", "4 5"]
      .iter()
      .enumerate()
      .map(|(index, ids)| Request {
        ordinal: index + 1,
        tag: format!("question-{}", index + 1),
        cap: 2,
        ids: ids.to_string(),
        seconds: 300,
        seed: false,
        screen: false,
        replay_case: None,
      })
      .collect();
    let mut log = HEADER.to_owned();
    for (arm, reused, delay, reset) in [("replay", 0, 0.6, 0.1), ("retain", 3, 0.4, 0.)] {
      let new = 6 - reused;
      log.push_str(&format!(
        "conversation={arm} turn=1 input_tokens=3 reused_tokens=0 new_prefill_tokens=3\n\
         repeat=1 output_tokens=1 ttft_s=1 wall_s=1 reset_s=0.1\nids 248046\nstop_reason=eos\n\
         second_token_wait_s={delay}\n\
         conversation={arm} turn=2 input_tokens=6 reused_tokens={reused} new_prefill_tokens={new}\n\
         repeat=1 output_tokens=2 ttft_s=1 wall_s=2 reset_s={reset}\n\
         ids 6 7\nstop_reason=max_new_tokens\n"
      ));
    }
    (prompts, log)
  }

  #[test]
  fn each_arm_consumes_the_previous_uncommitted_eos_and_only_one_load_is_counted() {
    let (prompts, log) = example();
    let rows = parse(&log, &prompts).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["setup_s"], 180.);
    assert!(rows.iter().skip(1).all(|v| v["setup_s"].is_null()));
    assert!(rows[0]["second_token_wait_s"].is_null());
    assert!(rows[2]["post_first_tok_s"].is_null());
    assert_eq!(rows[1]["second_token_wait_s"], 0.6);
    assert_eq!(rows[3]["second_token_wait_s"], 0.4);
    assert_eq!(rows[3]["new_prefill_tokens"], 3);
    assert_eq!(rows[3]["appended_tokens"], 2);
    let legacy = log
      .lines()
      .filter(|l| !l.starts_with("second_token_wait_s") && !l.starts_with("stop_reason"))
      .collect::<Vec<_>>()
      .join("\n");
    let old = parse(&legacy, &prompts).unwrap();
    assert!(old[1]["result"]["stop_reason"].is_null());
    assert!(old[3]["second_token_wait_s"].is_null());
    assert!(old[3]["state_match"].is_null());
  }

  #[test]
  fn inconsistent_output_history_timing_and_schedule_are_rejected() {
    let (prompts, log) = example();
    for (from, to) in [
      ("reused_tokens=3", "reused_tokens=4"),
      ("new_prefill_tokens=6", "new_prefill_tokens=5"),
      ("ids 6 7", "ids 6 8"),
      ("ids 6 7", "ids 248046 8"),
      ("stop_reason=eos", "stop_reason=max_new_tokens"),
      ("second_token_wait_s=0.6", "second_token_wait_s=nan"),
      ("wall_s=2", "wall_s=2 wall_s=3"),
      ("pipeline_stages=20", "pipeline_stages=16"),
      ("context_capacity=128", "context_capacity=512"),
      ("arm=overlap", "arm=overlap execution_backend=llm-session"),
      ("input_tokens=6", "input_tokens=7"),
    ] {
      assert!(
        parse(&log.replacen(from, to, 1), &prompts).is_err(),
        "{from}"
      );
    }
  }

  #[test]
  fn every_boundary_requires_a_complete_successful_verification() {
    let (mut prompts, text) = example();
    let mut log = String::from("conversation_check=on\n");
    let mut state = "recorded";
    for line in text.lines() {
      log.push_str(line);
      log.push('\n');
      if line.starts_with("conversation=retain") {
        state = "matched";
      }
      if line.starts_with("stop_reason") {
        let rows = if line.ends_with("eos") { 3 } else { 7 };
        log.push_str(&format!(
          "history_state={state} committed_rows={rows} state_payloads=83\nstate_check_s=0.1\n"
        ));
      }
    }
    let records = parse(&log, &prompts).unwrap();
    assert!(records
      .iter()
      .all(|v| v["status"] == "measured" && v["state_match"] == true));
    assert_eq!(records[3]["committed_rows"], 7);
    assert_eq!(records[3]["state_check_s"], 0.1);
    for (from, to) in [
      ("conversation_check=on", ""),
      ("history_state=matched", "history_state=recorded"),
      ("state_payloads=83", "state_payloads=82"),
      ("committed_rows=7", "committed_rows=8"),
      ("state_check_s=0.1", ""),
    ] {
      assert!(
        parse(&log.replacen(from, to, 1), &prompts).is_err(),
        "{from}"
      );
    }
    let dir = std::env::temp_dir().join(format!("qwen4-records-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("stdout.log"), log).unwrap();
    assert!(measurements(&dir, &prompts).is_err());
    let root = dir.join("states");
    fs::create_dir(&root).unwrap();
    for arm in ["replay", "retain"] {
      let ids = [1u32, 2, 3, 248046, 4, 5, 6, 7];
      for (turn, n, row) in [(1, 4, "3\t1\t3\teos"), (2, 8, "6\t2\t7\tmax_new_tokens")] {
        let path = root.join(format!("{arm}-{turn}"));
        fs::create_dir(&path).unwrap();
        let bytes: Vec<u8> = ids[..n]
          .iter()
          .copied()
          .flat_map(u32::to_le_bytes)
          .collect();
        fs::write(path.join("tokens.u32"), bytes).unwrap();
        let index = format!("input_tokens\toutput_tokens\tcommitted_rows\tstop_reason\n{row}\n");
        fs::write(path.join("state.tsv"), index).unwrap();
      }
    }
    assert_eq!(
      measurements(&dir, &prompts).unwrap()[3]["input_ids_match"],
      true
    );
    prompts[1].ids = "5 4".into();
    assert!(measurements(&dir, &prompts).is_err());
    fs::remove_dir_all(&dir).unwrap();
  }
}
