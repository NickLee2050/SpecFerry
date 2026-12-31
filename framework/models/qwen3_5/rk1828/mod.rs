//! Fixed and inspected mixed-width packages for Qwen3.5-0.8B.
mod generate;
pub mod mixed;
pub use generate::{generate, USAGE};

use crate::runtime::{metrics, Result};
use specferry_inference::text::QWEN35_08B;
use std::fmt::Write;

const WIDTH: usize = QWEN35_08B.hidden;
const VOCABULARY: usize = QWEN35_08B.vocabulary as usize;
const STOPS: [u32; 2] = [248044, 248046];
const GIB: u64 = 1 << 30;

struct Measurement<'a> {
  input: usize,
  ids: &'a [u32],
  stop: &'static str,
  reset: f64,
  prefill: f64,
  first: f64,
  wall: f64,
  times: &'a [f64],
}

impl Measurement<'_> {
  fn append(&self, data: &mut String) -> Result<()> {
    let Self {
      input,
      ids,
      stop,
      reset,
      prefill,
      first,
      wall,
      times,
    } = *self;
    let count = ids.len();
    let consumed = input + count - 1;
    if prefill > first || !metrics::valid_intervals(count, first, wall, times) {
      return Err("Inconsistent generation timings".into());
    }
    let rate = metrics::output_rate(count, wall).ok_or("Invalid generation duration")?;
    // Legacy JSON reports use measured intervals. The line protocol measures
    // post-first throughput over the remainder of the wall timer.
    let decode = metrics::decode_rate(count, 0., times.iter().sum())
      .map_or_else(|| "null".to_owned(), |v| v.to_string());
    write!(
      data,
      r#","tokens":{ids:?},"consumed":{consumed},"stop_reason":"{stop}""#
    )?;
    write!(
      data,
      r#","state_preparation_seconds":{reset},"replayed_prompt_tokens":0"#
    )?;
    write!(
      data,
      r#","prefill_seconds":{prefill},"first_token_seconds":{first}"#
    )?;
    write!(data, r#","total_seconds":{wall},"token_seconds":{times:?}"#)?;
    write!(
      data,
      r#","generated_tokens":{count},"decode_intervals":{}"#,
      times.len()
    )?;
    write!(
      data,
      r#","output_tokens_per_second":{rate},"decode_tokens_per_second":{decode}"#
    )?;
    Ok(())
  }

  fn record(&self, request: usize, repeat: usize) -> Result<String> {
    let Self {
      input,
      ids,
      stop,
      reset,
      first,
      wall,
      ..
    } = *self;
    let count = ids.len();
    if first <= 0. || (count > 1 && wall == first) {
      return Err("Invalid completed generation".into());
    }
    let rate = metrics::output_rate(count, wall).ok_or("Invalid generation duration")?;
    let mut record = format!("request={request} input_tokens={input}\n");
    write!(
      record,
      "repeat={repeat} output_tokens={count} ttft_s={first:.9}"
    )?;
    writeln!(record, " wall_s={wall:.9} output_tok_s={rate:.9}")?;
    if let Some(post_first) = metrics::decode_rate(count, first, wall) {
      writeln!(record, "post_first_tok_s={post_first:.9}")?;
    }
    write!(record, "reset_s={reset:.9}\nids")?;
    for id in ids {
      write!(record, " {id}")?;
    }
    writeln!(record, "\nstop_reason={stop}")?;
    Ok(record)
  }
}

#[test]
fn request_record_distinguishes_first_and_followup_tokens() {
  let mut sample = Measurement {
    input: 64,
    ids: &[4, 6],
    stop: "eos",
    reset: 0.,
    prefill: 0.5,
    first: 1.,
    wall: 2.,
    times: &[1.],
  };
  let record = sample.record(7, 2).unwrap();
  assert!(record.starts_with("request=7 input_tokens=64\nrepeat=2 output_tokens=2"));
  assert!(record.contains("post_first_tok_s=1."));
  assert!(record.contains("ids 4 6\nstop_reason=eos"));
  sample.ids = &[6];
  sample.times = &[];
  assert!(!sample.record(1, 1).unwrap().contains("post_first_tok_s"));
}
