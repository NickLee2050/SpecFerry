//! Aggregate host timings emitted by one resident Gemma MoE diagnostic request.
use super::{json, Query, Report};

// Gemma's resident diagnostic accepts only full M128 blocks (model/prefill.rs).
const PREFILL_ROWS: u64 = 128;

const PARTS: [&str; 9] = [
  "select",
  "input",
  "attention",
  "route_read",
  "route_cpu",
  "route_write",
  "relay",
  "ffn",
  "output",
];

fn number(line: &str, field: &str) -> Query<u64> {
  let mut values = line.split_whitespace().filter_map(|pair| {
    let (key, value) = pair.split_once('=')?;
    (key == field).then_some(value)
  });
  values
    .next()
    .and_then(|v| v.parse::<u64>().ok())
    .filter(|_| values.next().is_none())
    .ok_or_else(|| format!("Missing, duplicate or invalid {field} in resident trace"))
}

pub(super) fn parse(text: &str) -> Query<Report> {
  let mut report = Report::new(&[
    "input",
    "phase",
    "steps",
    "step_ms",
    "attention_ms",
    "ffn_ms",
    "route_cpu_ms",
    "route_read_ms",
    "route_write_ms",
    "relay_ms",
    "input_ms",
    "output_ms",
    "select_ms",
    "greedy_ms",
    "other_ms",
  ]);
  report.summary = json!({"scope":"resident_moe_trace","use":"diagnostic"});
  let mut outputs = text.lines().filter(|s| s.starts_with("repeat="));
  let output = number(
    outputs.next().ok_or("Incomplete resident trace")?,
    "output_tokens",
  )?;
  if output == 0 || outputs.next().is_some() {
    return Err("Expected one completed resident request".into());
  }
  let mut lines = text.lines().filter(|s| s.starts_with("resident_phase="));
  let mut config = None;
  for (name, phase, steps) in [
    ("prefill", "prefill_total", 1),
    ("first_decode", "first_decode", u64::from(output > 1)),
    (
      "remaining_decode",
      "later_decode_mean",
      output.saturating_sub(2),
    ),
  ] {
    if steps == 0 {
      continue;
    }
    let prefix = format!("resident_phase={name} ");
    let mut next = || {
      lines
        .next()
        .and_then(|s| s.strip_prefix(prefix.as_str()))
        .ok_or_else(|| format!("Missing or misplaced resident phase {name}"))
    };
    let header = next()?;
    let layers = number(header, "layers")?;
    let input = number(header, "input_tokens")?;
    if layers == 0
      || input == 0
      || number(header, "steps")? != steps
      || *config.get_or_insert((layers, input)) != (layers, input)
    {
      return Err(format!("Inconsistent request dimensions in {name}"));
    }
    let mut sums = [0u64; PARTS.len()];
    let expected_calls = if name == "prefill" {
      if input % PREFILL_ROWS != 0 {
        return Err("Resident Prefill requires full M128 blocks".into());
      }
      input / PREFILL_ROWS
    } else {
      steps
    };
    for i in 0..layers {
      let line = next()?;
      if number(line, "layer")? != i || number(line, "calls")? != expected_calls {
        return Err(format!(
          "Unexpected {name} layer order or call count at {i}"
        ));
      }
      for (sum, part) in sums.iter_mut().zip(PARTS) {
        *sum = sum
          .checked_add(number(line, &format!("{part}_us"))?)
          .ok_or("Time overflow")?;
      }
    }
    let ms = |us: u64| us as f64 / (steps as f64 * 1000.0);
    let elapsed = number(header, "step_us")?;
    let greedy = number(header, "greedy_us")?;
    let mut other = elapsed
      .checked_sub(greedy)
      .ok_or("Impossible greedy time")?;
    let mut row = json!({"input":input, "phase":phase, "steps":steps, "layers":layers,
      "calls_per_layer":expected_calls,"step_ms":ms(elapsed),"greedy_ms":ms(greedy),
      "use":"diagnostic"});
    for (us, key) in sums.into_iter().zip(PARTS) {
      other = other
        .checked_sub(us)
        .ok_or("Resident intervals exceed elapsed time")?;
      row[format!("{key}_ms")] = json!(ms(us));
    }
    row["other_ms"] = json!(ms(other));
    report.rows.push(row);
  }
  if lines.next().is_some() {
    return Err("Unexpected extra resident timing records".into());
  }
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn resident_steps_are_disjoint_and_complete() {
    let mut text = String::new();
    for (phase, n) in [("prefill", 1), ("first_decode", 1), ("remaining_decode", 2)] {
      text.push_str(&format!(
        "resident_phase={phase} steps={n} layers=1 input_tokens=128 greedy_us=10 step_us=2000\n\
         resident_phase={phase} layer=0 calls={n} select_us=1 input_us=2 attention_us=1000 \
         route_read_us=3 route_cpu_us=4 route_write_us=5 relay_us=6 ffn_us=500 output_us=7\n"
      ));
    }
    text.push_str("repeat=1 output_tokens=4\n");
    let rows = parse(&text).unwrap().rows;
    assert_eq!(rows[1]["attention_ms"], 1.0);
    assert_eq!(rows[2]["attention_ms"], 0.5);
    assert_eq!(rows[2]["other_ms"], 0.231);
    let longer = text.replace("input_tokens=128", "input_tokens=256");
    let longer = longer.replacen("calls=1", "calls=2", 1);
    assert_eq!(parse(&longer).unwrap().rows[0]["calls_per_layer"], 2);
    for (old, new) in [
      ("layer=0", "layer=1"),
      ("input_tokens=128", "input_tokens=256"),
      ("input_tokens=128", "input_tokens=129"),
      ("calls=2", "calls=1"),
      ("ffn_us=500", "ffn_us=1500"),
      ("output_tokens=4", "output_tokens=2"),
    ] {
      assert!(parse(&text.replace(old, new)).is_err());
    }
  }
}
