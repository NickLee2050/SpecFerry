//! Independent Qwen4 runs. The supervisor supplies verified references and raw runner outputs.
use super::Request;
use crate::common::Query;
use crate::validate::Distances;
use crate::workflow::{error, identifier};
use serde_json::{json, Value};
use specferry_inference::{fp16, metrics};
use std::{
  collections::HashSet,
  fs,
  io::{Error, Result},
  path::Path,
};

const WIDTH: usize = 2048;
const ROUNDS: usize = 16;

// The case name is the deployment directory accepted by the shared-expert runner.
fn modes(case: &str) -> Result<(&'static [&'static str], usize)> {
  let parts = case.split('-').collect::<Vec<_>>();
  match parts.as_slice() {
    ["expand", "1", "1", "1"] => Ok((&["host", "reuse"], ROUNDS)),
    ["expand", "1", "128", "1"] => Ok((&["host", "reuse"], 128)),
    ["joined", "1", "16" | "32" | "64", "1"] => Ok((&["sharded"], 128)),
    ["joined", "1", "128", "1"] => Ok((&["joined", "padded"], 128)),
    ["joined", "1", "127", "1"] => Ok((&["joined"], 127)),
    ["joined", "1", "1", "1" | "2" | "4" | "8"] => Ok((&["joined"], ROUNDS)),
    ["joined", "1", "128", "2" | "4" | "8"] | ["joined", "4", "32", "1" | "2" | "4" | "8"] => {
      Ok((&["joined"], 128))
    }
    _ => Err(Error::other(format!(
      "Unsupported shared-expert case {case}"
    ))),
  }
}

pub(super) fn cases(path: &Path, budget: u32) -> Query<Vec<Request>> {
  let text = fs::read_to_string(path).map_err(error)?;
  let mut lines = text.lines();
  if lines.next() != Some("tag\tcase\tseconds") {
    return Err("Expected TSV header: tag, case, seconds".into());
  }
  let mut tags = HashSet::new();
  let mut rows = Vec::new();
  for line in lines {
    let fields = line.split('\t').collect::<Vec<_>>();
    let [tag, case, seconds] = fields.as_slice() else {
      return Err("Invalid expert case".into());
    };
    identifier(tag)?;
    modes(case).map_err(error)?;
    let seconds = seconds.parse().map_err(error)?;
    if !tags.insert(*tag) || !(1..=budget).contains(&seconds) {
      return Err(format!("Duplicate tag or invalid budget: {tag}"));
    }
    rows.push(Request {
      ordinal: rows.len() + 1,
      tag: tag.to_string(),
      seconds,
      replay_case: Some(case.to_string()),
      ids: String::new(),
      cap: 0,
      seed: false,
      screen: false,
    });
  }
  if rows.is_empty() {
    return Err("Empty expert case table".into());
  }
  Ok(rows)
}

fn hybrid(row: &Request, text: &str, expected: &str) -> Result<Value> {
  let invalid = || Error::other("Invalid hybrid generation or reference");
  let mut lines = text.lines().filter_map(|s| s.strip_prefix("ids="));
  let (ids, fields) = lines
    .next()
    .and_then(|s| s.split_once(" ttft_s="))
    .ok_or_else(invalid)?;
  let ids: Vec<u32> = serde_json::from_str(ids)?;
  let reference = expected
    .split_whitespace()
    .map(str::parse::<u32>)
    .collect::<std::result::Result<Vec<_>, _>>()
    .map_err(Error::other)?;
  let mut fields = fields.split_whitespace();
  let time = |s: Option<&str>| {
    s.and_then(|v| v.parse::<f64>().ok())
      .filter(|v| v.is_finite() && *v > 0.)
      .ok_or_else(invalid)
  };
  let first = time(fields.next())?;
  let wall = time(fields.next().and_then(|s| s.strip_prefix("wall_s=")))?;
  let n = ids.len();
  let rate = metrics::decode_rate(n, first, wall);
  if lines.next().is_some()
    || n == 0
    || n > row.cap as usize
    || reference.is_empty()
    || reference.len() > row.cap as usize
    || first > wall
    || (n > 1 && rate.is_none())
  {
    return Err(invalid());
  }
  let matches = ids.iter().zip(&reference).filter(|(a, b)| a == b).count();
  let mismatch = (0..n.max(reference.len())).find(|&i| ids.get(i) != reference.get(i));
  Ok(
    json!({"tag":row.tag,"input":row.ids.split_whitespace().count(),"output":n,
    "output_tok_s":n as f64/wall,"ttft_s":first,"wall_s":wall,"post_first_tok_s":rate,
    "result":{"ids":ids,"matching":matches,"first_mismatch_zero_based":mismatch},
    "backend":"mixed", "compile_backend":"mixed","execution_backend":"mixed",
    "segments":[{"layers":"L0 + PLE","backend":"specferry"},
        {"layers":"L1-39","backend":"llm-session"}],
    "ids_match":ids==reference,"scope":"generation","status":"diagnostic"}),
  )
}

fn timing(text: &str, mode: &str) -> Result<[[f64; 3]; 3]> {
  let mut samples: [Vec<u64>; 3] = Default::default();
  for line in text
    .lines()
    .filter(|line| line.split(',').next() == Some(mode))
  {
    let mut fields = line.split(',').skip(1);
    let mut next = || {
      fields
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| Error::other("Malformed expert timing"))
    };
    let (index, graph, relay, wall) = (next()?, next()?, next()?, next()?);
    if index != samples[0].len() as u64 + 1
      || graph == 0
      || wall == 0
      || (mode != "sharded" && wall < graph.saturating_add(relay))
    {
      return Err(Error::other("Inconsistent expert timing"));
    }
    for (values, value) in samples.iter_mut().zip([graph, relay, wall]) {
      values.push(value);
    }
  }
  if samples[0].len() != ROUNDS {
    return Err(Error::other("Expected 16 timed rounds per mode"));
  }
  Ok(samples.map(|mut v| {
    v.sort_unstable();
    let median = (v[7] as f64 + v[8] as f64) / 2.;
    [median, v[0] as f64, v[15] as f64].map(|n| n / 1000.)
  }))
}

fn exact(path: &Path, len: usize) -> Result<Vec<u8>> {
  if fs::metadata(path)?.len() != len as u64 {
    return Err(Error::other("Wrong replay tensor size"));
  }
  fs::read(path)
}

pub(crate) fn expert(dir: &Path, reference: &Path, tag: &str, case: &str) -> Result<Vec<Value>> {
  let (modes, rows) = modes(case)?;
  let text = fs::read_to_string(dir.join("stdout.log"))?;
  let expected = exact(reference, ROUNDS * WIDTH * 4)?;
  let mut host = None;
  let mut records = Vec::new();
  for &mode in modes {
    let [graph, relay, wall] = timing(&text, mode)?;
    let rows = if mode == "padded" { 127 } else { rows };
    let values = exact(&dir.join(format!("outputs/{mode}.f16")), rows * WIDTH * 2)?;
    let mut diff = Distances::default();
    let mut valid = !text
      .lines()
      .any(|line| line.starts_with(&format!("unstable mode={mode} ")));
    for (i, row) in values.chunks_exact(WIDTH * 2).enumerate() {
      let mut nonzero = false;
      for (j, pair) in row.chunks_exact(2).enumerate() {
        let offset = ((i % ROUNDS) * WIDTH + j) * 4;
        let x = f32::from_le_bytes(expected[offset..offset + 4].try_into().unwrap());
        let y = fp16::to_float(u16::from_le_bytes([pair[0], pair[1]]));
        if !x.is_finite() {
          return Err(Error::other("Nonfinite expert reference"));
        }
        nonzero |= y != 0.;
        valid &= y.is_finite();
        diff.add(x.into(), y.into());
      }
      valid &= nonzero;
    }
    valid &=
      diff.cosine().is_some_and(|v| v >= 0.99) && diff.relative_l2().is_some_and(|v| v <= 0.1);
    if mode == "reuse" {
      valid &= host.as_ref() == Some(&values);
    }
    if mode == "host" {
      host = Some(values);
    }
    records.push(
      json!({"tag":tag,"case":case,"mode":mode,"scope":"operator replay",
      "graph_us":graph[0],"relay_us":relay[0],"wall_us":wall[0],"graph_us_range":&graph[1..],
      "relay_us_range":&relay[1..],"wall_us_range":&wall[1..],
      "result":{"cosine":diff.cosine(),"rel_l2":diff.relative_l2(),"max_abs":diff.max_error},
      "status":if valid {"measured"} else {"diagnostic"}}),
    );
  }
  Ok(records)
}

pub(super) fn measurements(dir: &Path, row: &Request) -> Result<Vec<Value>> {
  if let Some(case) = &row.replay_case {
    return expert(dir, &dir.join("expected.f32"), &row.tag, case);
  }
  let text = fs::read_to_string(dir.join("stdout.log"))?;
  let expected = fs::read_to_string(dir.join("expected.ids"))?;
  Ok(vec![hybrid(row, &text, &expected)?])
}
