use super::{Launch, Profile};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Error, Result};

pub(super) struct Sample {
  pub tag: String,
  pub signature: Value,
  pub count: u32,
  pub rate: f64,
  pub record: Value,
}

fn fields(text: &str) -> Result<HashMap<&str, &str>> {
  let mut map = HashMap::new();
  for (key, value) in text
    .split_ascii_whitespace()
    .filter_map(|s| s.split_once('='))
  {
    if map.insert(key, value).is_some() {
      return Err(Error::other(format!("Duplicate {key}")));
    }
  }
  Ok(map)
}

pub(super) fn validate(profile: Profile, job: &Launch, text: &str) -> Result<Vec<Sample>> {
  let session = profile == Profile::Gemma12W4;
  let text_runner = matches!(profile, Profile::Qwen35Dense | Profile::GemmaMoe);
  let trials = text_runner || profile == Profile::GemmaE4b;
  let marker = match profile {
    Profile::Gemma12W4 => "callbacks=",
    Profile::Qwen4W6 => "request=",
    _ => "trial=",
  };
  let separator = format!("\n{marker}");
  let mut blocks = text.split(&separator);
  let header = blocks.next().unwrap();
  if trials {
    let config = header
      .lines()
      .find(|s| s.starts_with("precision="))
      .ok_or_else(|| Error::other("Missing dense deployment header"))?;
    let settings = fields(config)?;
    let is = |key, val: &str| settings.get(key) == Some(&val);
    let precision = profile.binding().precision.to_ascii_uppercase();
    if !is("precision", &precision)
      || !is("capacity", &profile.capacity().to_string())
      || (text_runner && !is("requests", &job.rows.len().to_string()))
      || (profile == Profile::GemmaE4b
        && (!is("rows", "128") || !is("packed", "true") || !is("wide_ports", "ProducersOnly")))
    {
      return Err(Error::other("Dense deployment differs from profile"));
    }
  }
  let setup = if session {
    "session_setup_s="
  } else {
    "prepare_s="
  };
  let setup_s = header
    .split_ascii_whitespace()
    .find_map(|s| s.strip_prefix(setup))
    .and_then(|s| s.parse::<f64>().ok())
    .filter(|v| v.is_finite() && *v > 0.)
    .ok_or_else(|| Error::other("Missing setup timing"))?;
  let blocks: Vec<_> = blocks.collect();
  if blocks.len() != job.rows.len() {
    return Err(Error::other("Wrong request count"));
  }
  let mut samples = Vec::new();
  for (index, (r, block)) in job.rows.iter().zip(blocks).enumerate() {
    let block = format!("{marker}{block}");
    let data = fields(&block)?;
    let invalid = || Error::other(format!("Invalid generation for {}", r.tag));
    let number = |key: &str| {
      data
        .get(key)
        .and_then(|s| s.parse::<u32>().ok())
        .ok_or_else(invalid)
    };
    let timing = |key: &str| {
      data
        .get(key)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or_else(invalid)
    };
    let count = number("output_tokens")?;
    let mut lines = block.lines().filter_map(|line| line.strip_prefix("ids "));
    let ids = lines
      .next()
      .ok_or_else(invalid)?
      .split_ascii_whitespace()
      .map(str::parse::<u32>)
      .collect::<std::result::Result<Vec<_>, _>>()
      .map_err(|_| invalid())?;
    let stop = *data.get("stop_reason").ok_or_else(invalid)?;
    let input = number(if text_runner { "n" } else { "input_tokens" })?;
    let reset = timing(if text_runner {
      "reset_and_validate_s"
    } else {
      "reset_s"
    })?;
    let (first, wall) = (timing("ttft_s")?, timing("wall_s")?);
    let valid_mode = match profile {
      Profile::Qwen35Dense => data.get("schedule") == Some(&"PipelineDelta"),
      Profile::GemmaMoe => number("delta_threads")? == 1,
      Profile::GemmaE4b => {
        data.get("schedule") == Some(&"wide")
          && data.get("wide") == Some(&"true")
          && number("m1_tail")? == 0
      }
      _ => true,
    };
    if lines.next().is_some()
      || !valid_mode
      || (text_runner && data.get("kv_sync") != Some(&"ranged"))
      || (trials && number("trial")? as usize != index)
      || (!trials && number("request")? as usize != index + 1)
      || number("repeat")? != 1
      || input as usize != r.ids.split_whitespace().count()
      || count == 0
      || count > r.cap
      || ids.len() != count as usize
      || !(stop == "eos" || (stop == "max_new_tokens" && count == r.cap))
      || first == 0.
      || first > wall
      || (count > 1 && first == wall)
      || (index > 0 && reset == 0.)
    {
      return Err(invalid());
    }
    let mut signature = json!({"ids":ids,"stop_reason":stop});
    if session {
      let hidden = number("terminal_id_hidden")?;
      let callbacks = number("callbacks")?;
      if hidden > 1
        || callbacks.checked_add(hidden) != Some(count)
        || (hidden == 1 && stop != "eos")
      {
        return Err(invalid());
      }
      signature["callbacks"] = json!(callbacks);
      signature["terminal_id_hidden"] = json!(hidden);
    }
    let rate = specferry_inference::metrics::decode_rate(count as usize, first, wall).unwrap_or(0.);
    let record = json!({
      "tag": r.tag,
      "ordinal": r.ordinal,
      "index": index + 1,
      "cap": r.cap,
      "input": input,
      "output": count,
      "result": signature,
      "wall_s": wall,
      "ttft_s": first,
      "reset_s": reset,
      "setup_s": (index == 0).then_some(setup_s),
      "output_tok_s": count as f64 / wall,
      "post_first_tok_s": (count > 1).then_some(rate)
    });
    samples.push(Sample {
      tag: r.tag.clone(),
      signature,
      record,
      count,
      rate,
    });
  }
  Ok(samples)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::bench::schedule::Request;

  #[test]
  fn native_trials_ignore_audit_but_check_the_measured_variant() {
    let rows = [Request {
      ordinal: 2,
      tag: "trial".to_owned(),
      ids: "3 4".to_owned(),
      seed: false,
      screen: false,
      cap: 2,
      seconds: 300,
    }];
    let launch = Launch {
      name: "job".to_owned(),
      rows: &rows,
      seconds: 300,
      arm: "grouped",
    };
    for (profile, output) in [
      (
        Profile::GemmaMoe,
        "precision=W6A16 capacity=512 requests=1 prepare_s=117\n\
        trial=0 n=2\ndelta_threads=1\nreset_and_validate_s=0.1\nkv_sync=ranged",
      ),
      (
        Profile::Qwen35Dense,
        "precision=W4A16 capacity=512 requests=1 prepare_s=95\n\
        trial=0 n=2\nschedule=PipelineDelta\nreset_and_validate_s=0.1\nkv_sync=ranged",
      ),
      (
        Profile::GemmaE4b,
        "precision=W4A16 capacity=1024 packed=true rows=128 \
        wide_ports=ProducersOnly prepare_s=130\naudit=wide\nids 99\n\
        trial=0 schedule=wide m1_tail=0\nwide=true input_tokens=2 reset_s=0.1",
      ),
    ] {
      let text = format!(
        "{output}\nrepeat=1 output_tokens=2 ttft_s=1 wall_s=2 \
        stop_reason=max_new_tokens\nids 5 6\n"
      );
      let parsed = validate(profile, &launch, &text).unwrap();
      assert_eq!(parsed[0].signature["ids"], json!([5, 6]));
      assert!(validate(
        profile,
        &launch,
        &text
          .replace("schedule=", "schedule=other")
          .replace("delta_threads=1", "delta_threads=2")
      )
      .is_err());
      assert!(validate(profile, &launch, &text.replace("capacity=", "capacity=9")).is_err());
    }
  }
}
