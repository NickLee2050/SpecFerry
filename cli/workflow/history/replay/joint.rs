//! Pair measured Prefill schedules within a single process. Ignore warmup and audit IDs.
use super::prefill::{fields, number};
use super::{finite, json, origin, read, Path, Query, Value};
use crate::experiments::provenance;
use std::collections::HashSet;

// The TSV declares each histogram's bins. Require the same names, order and
// values in the runtime log, including when new shape banks are added.
struct Bins<'a> {
  widths: Vec<&'a str>,
  capacities: Vec<&'a str>,
}

impl<'a> Bins<'a> {
  fn parse(line: &'a str) -> Query<Self> {
    let columns = line.split('\t').collect::<Vec<_>>();
    let suffix = [
      "history_bytes",
      "ttft_s",
      "wall_s",
      "second_s",
      "decode_tps",
      "reference_ids",
    ];
    let bins = columns
      .strip_prefix(&["input", "schedule"])
      .and_then(|rest| rest.strip_suffix(&suffix))
      .ok_or("Unexpected schedule header")?;
    let split = bins.partition_point(|b| b.starts_with('m'));
    let axis = |names: &[&'a str], prefix: char| -> Query<Vec<&'a str>> {
      if names.is_empty() {
        return Err("Missing histogram".into());
      }
      let mut last = 0;
      for name in names {
        let n = number(name.strip_prefix(prefix).ok_or("Invalid histogram axis")?)?;
        if n <= last {
          return Err("Unordered or duplicate histogram bins".into());
        }
        last = n;
      }
      Ok(names.to_vec())
    };
    Ok(Self {
      widths: axis(&bins[..split], 'm')?,
      capacities: axis(&bins[split..], 'c')?,
    })
  }
}

fn histogram<'a>(line: &'a str, names: &[&str]) -> Query<(Vec<&'a str>, u64)> {
  let mut words = line.split_whitespace();
  let mut bins = Vec::new();
  let mut sum = 0u64;
  for name in names {
    let value = words
      .next()
      .and_then(|s| s.strip_prefix(name))
      .and_then(|s| s.strip_prefix("_blocks="))
      .ok_or("Unexpected histogram bin")?;
    sum = sum
      .checked_add(number(value)?)
      .ok_or("Invalid block count")?;
    bins.push(value);
  }
  if words.next().is_some() {
    return Err("Extra histogram bin".into());
  }
  Ok((bins, sum))
}

fn trial(bins: &Bins<'_>, text: &str, tsv: &str, index: usize, arm: &str) -> Query<Value> {
  let mut lines = text.lines();
  let mut next = || lines.next().ok_or("Incomplete schedule trial");
  let [id, schedule, tail] = fields(next()?, ["trial", "schedule", "m1_tail"])?;
  let (c, c_total) = histogram(next()?, &bins.capacities)?;
  let (m, m_total) = histogram(next()?, &bins.widths)?;
  let [bytes] = fields(next()?, ["history_bytes"])?;
  let [blocks, wide, single, decode, _] = fields(
    next()?,
    [
      "wide_blocks",
      "wide_rows",
      "single_rows",
      "decode_rows",
      "incremental_calls",
    ],
  )?;
  let [kind, repeat, input, output, reset, first, wall, second, _, rate, stop] = fields(
    next()?,
    [
      "wide",
      "repeat",
      "input_tokens",
      "output_tokens",
      "reset_s",
      "ttft_s",
      "wall_s",
      "first_decode_s",
      "output_tok_s",
      "post_first_tok_s",
      "stop_reason",
    ],
  )?;
  let ids = next()?
    .strip_prefix("ids ")
    .ok_or("Missing output IDs")?
    .split_whitespace()
    .map(number)
    .collect::<Query<Vec<_>>>()?;
  let (n, k) = (number(input)?, number(output)?);
  let (t, w, s, d) = (
    finite(first)?,
    finite(wall)?,
    finite(second)?,
    finite(rate)?,
  );
  if number(id)? != index as u64
    || schedule != arm
    || tail != "1"
    || kind != "true"
    || repeat != "1"
    || stop != "eos"
    || n == 0
    || k < 2
    || ids.len() as u64 != k
    || number(decode)? != k - 1
    || number(wide)?.checked_add(number(single)?) != Some(n)
    || m_total != number(blocks)?
    || c_total != number(blocks)?
    || number(bytes)? == 0
    || t <= 0.
    || w <= t
    || s <= 0.
    || s > w - t + 2e-6
    || d <= 0.
    || finite(reset)? < 0.
    || ((w - t) * d - (k - 1) as f64).abs() > (w - t + d + 1.) * 1e-6
  {
    return Err(format!("Invalid {arm} trial {index}"));
  }
  // The controller verifies IDs against its independent request reference.
  let (record, reference) = tsv.rsplit_once('\t').ok_or("Missing reference result")?;
  let mut columns = record.split('\t');
  // Some recorders serialize decimal durations without trailing zeroes.
  // Compare numbers exactly while keeping counters and identities textual.
  for value in [input, arm]
    .into_iter()
    .chain(m.iter().copied())
    .chain(c.iter().copied())
    .chain([bytes])
  {
    if columns.next() != Some(value) {
      return Err(format!("TSV disagrees with {arm} trial {index}"));
    }
  }
  for duration in [t, w, s, d] {
    if finite(columns.next().ok_or("Missing schedule timing")?)? != duration {
      return Err(format!("TSV disagrees with {arm} trial {index}"));
    }
  }
  if columns.next().is_some() {
    return Err(format!("TSV disagrees with {arm} trial {index}"));
  }
  Ok(
    json!({"scope":"paired generation","index":index,"arm":arm,"input":n,"output":k,
    "ids":ids,"reference_ids":reference,
    "m_bins":bins.widths.join("/"), "c_bins":bins.capacities.join("/") ,
    "m_blocks":m.join("/"),"c_blocks":c.join("/"),
    "history_bytes":number(bytes)?,"reset_s":finite(reset)?,"ttft_s":t,"wall_s":w,
    "post_first_tok_s":d,"second_token_wait_s":s,"single_rows":number(single)?}),
  )
}

pub(super) fn parse(dir: &Path, key: &str, text: &str, info: &Value) -> Query<Vec<Value>> {
  let line = text
    .lines()
    .find(|s| s.starts_with("resident="))
    .ok_or("Missing placement")?;
  let [resident, depth, early] = fields(line, ["resident", "executed", "early"])?;
  let (resident, depth) = (number(resident)?, number(depth)?);
  let valid = read(dir, &format!("{key}.valid")).is_ok_and(|v| !v.trim().is_empty())
    && [".invalid", ".failed"]
      .iter()
      .all(|s| !dir.join(format!("{key}{s}")).try_exists().unwrap_or(true))
    && dir.parent().is_some_and(|root| {
      ["control/halt", "qualify/halt"]
        .iter()
        .all(|s| !root.join(s).try_exists().unwrap_or(true))
    });
  if let Some(result) = text.lines().find_map(|s| s.strip_prefix("partial_equal=")) {
    let mut row = json!({"scope":"partial state","depth":depth,"resident":resident,
      "early":early=="true","identical":result=="true","status":"diagnostic"});
    origin::apply(&mut row, info, &Value::Null);
    return Ok(vec![row]);
  }
  let table = read(dir, &format!("{key}.tsv"))?;
  let mut lines = table.lines();
  let bins = Bins::parse(lines.next().ok_or("Missing schedule header")?)?;
  // The audit declares the ordered arms once, before warmup and measured requests.
  let arms = audit_arms(text)?;
  let mut out = Vec::new();
  let trials = text.split("\ntrial=").skip(1).map(|s| format!("trial={s}"));
  let passed = valid
    && depth == 42
    && early == "false"
    && info["model"] == "gemma4-e4b"
    && info["capacity"] == 2048
    && info["decoder"] == "w4a16"
    && info["release"] == "recorded"
    && info["policy"] == "greedy"
    && text
      .lines()
      .any(|s| s.starts_with("precision=W4A16 capacity=2048 "))
    && text.lines().last() == Some("e4b_validation=passed")
    && text
      .lines()
      .filter(|s| s.starts_with("arithmetic_42="))
      .eq(std::iter::repeat_n("arithmetic_42=true", arms.len()))
    && arms[1..].iter().all(|arm| {
      let label = format!("{}_{arm}_equal=", arms[0]);
      text
        .lines()
        .filter_map(|s| s.strip_prefix(&label))
        .eq(["true"])
    });
  let mut index = 0;
  let mut trials = trials.peekable();
  while trials.peek().is_some() {
    let mut group = Vec::with_capacity(arms.len());
    for arm in &arms {
      let data = trials.next().ok_or("Incomplete schedule group")?;
      let mut row = trial(
        &bins,
        &data,
        lines.next().ok_or("Missing schedule row")?,
        index,
        arm,
      )?;
      row["resident"] = json!(resident);
      row["depth"] = json!(depth);
      row["status"] = json!("diagnostic");
      origin::apply(&mut row, info, &Value::Null);
      group.push(row);
    }
    compare_group(&mut group, passed)?;
    out.extend(group);
    index += 1;
  }
  if out.is_empty() || lines.next().is_some() {
    return Err("Schedule row count mismatch".into());
  }
  Ok(out)
}

fn audit_arms(text: &str) -> Query<Vec<&str>> {
  let mut seen = HashSet::new();
  let mut arms = Vec::new();
  for line in text.lines().filter(|s| s.starts_with("audit=")) {
    let [name, tail] = fields(line, ["audit", "m1_tail"])?;
    super::identifier(name)?;
    if !seen.insert(name) || tail != "1" {
      return Err("Ambiguous schedule audit".into());
    }
    arms.push(name);
  }
  if arms.len() < 2 {
    return Err("Missing schedule comparison".into());
  }
  Ok(arms)
}

// Only compare trials from one invocation, request and audit. Block counts
// are a histogram, not proof of identical execution order or cache contents.
fn compare_group(group: &mut [Value], passed: bool) -> Query<()> {
  let base = &group[0];
  if group
    .iter()
    .any(|r| r["input"] != base["input"] || r["index"] != base["index"])
  {
    return Err("Different inputs in schedule group".into());
  }
  let identical = group.iter().all(|r| r["ids"] == base["ids"]);
  let accepted = passed
    && identical
    && group
      .iter()
      .all(|r| r["backend"] == "specferry" && r["reference_ids"] == "match");
  let baseline = base["arm"].clone();
  let conflicts: Vec<_> = group
    .iter()
    .map(|a| {
      group.iter().any(|b| {
        ["m_blocks", "c_blocks", "single_rows"]
          .iter()
          .all(|k| a[*k] == b[*k])
          && a["history_bytes"] != b["history_bytes"]
      })
    })
    .collect();
  for (row, conflict) in group.iter_mut().zip(conflicts) {
    row["baseline"] = baseline.clone();
    row["identical"] = json!(identical);
    row["same_blocks_different_kv"] = json!(conflict);
    if accepted {
      row["status"] = json!("matched");
      row["quality"] = json!("ids-match");
      row["timing_valid"] = json!(true);
      provenance::stamp(row, "specferry", true);
    }
  }
  if accepted {
    let (a, rest) = group.split_first_mut().unwrap();
    for b in rest {
      for (key, metric, invert) in [
        ("ttft_x", "ttft_s", false),
        ("wall_x", "wall_s", false),
        ("decode_x", "post_first_tok_s", true),
        ("kv_saved_pct", "history_bytes", true),
      ] {
        let x = a[metric].as_f64().ok_or("Missing baseline metric")?;
        let y = b[metric].as_f64().ok_or("Missing candidate metric")?;
        let ratio = if invert { y / x } else { x / y };
        b[key] = json!(if key == "kv_saved_pct" {
          100. * (1. - ratio)
        } else {
          ratio
        });
      }
    }
  }
  Ok(())
}

#[test]
fn schedule_group_requires_complete_evidence() {
  let header =
    "input schedule m8 m16 c512 history_bytes ttft_s wall_s second_s decode_tps reference_ids";
  let tsv = header.replace(' ', "\t");
  let axes = Bins::parse(&tsv).unwrap();
  assert_eq!(
    histogram("m8_blocks=1 m16_blocks=0", &axes.widths)
      .unwrap()
      .1,
    1
  );
  assert!(histogram("m8_blocks=1 m32_blocks=0", &axes.widths).is_err());
  assert!(Bins::parse(&tsv.replace("m16", "m8")).is_err());
  let audit = "audit=a m1_tail=1\naudit=b m1_tail=1\naudit=c m1_tail=1";
  assert_eq!(audit_arms(audit).unwrap(), ["a", "b", "c"]);
  assert!(audit_arms(&format!("{audit}\naudit=a m1_tail=1")).is_err());
  let row = json!({"arm":"a","ids":[1,2],"backend":"specferry","reference_ids":"match",
    "input":12,"index":0,"ttft_s":4.,"wall_s":6.,"post_first_tok_s":0.5,
    "m_blocks":"1","c_blocks":"1","single_rows":0,"history_bytes":10});
  let mut group = vec![row; 3];
  group[1]["ttft_s"] = json!(2.);
  group[2]["history_bytes"] = json!(5);
  for key in ["backend", "reference_ids", "ids"] {
    let mut invalid = group.clone();
    invalid[2][key] = json!("mixed");
    compare_group(&mut invalid, true).unwrap();
    assert!(invalid[1].get("ttft_x").is_none());
  }
  compare_group(&mut group, true).unwrap();
  assert_eq!(group[1]["ttft_x"], 2.);
  assert_eq!(group[2]["kv_saved_pct"], 50.);
  assert_eq!(group[1]["same_blocks_different_kv"], true);
}
