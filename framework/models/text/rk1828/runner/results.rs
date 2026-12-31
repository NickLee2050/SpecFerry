//! The existing runner output is also consumed by the supervised batch readers.
use specferry_inference::text::rk1828::TextProfile;
use specferry_rk1828::runtime::{generation::Generation, Result};
use specferry_rk1828::text::qwen::AttentionMode;
use std::fmt::Write;
use std::time::Instant;

pub(super) fn report(
  i: usize,
  result: &Generation,
  reset_start: Instant,
  ranged: bool,
) -> Result<()> {
  println!(
    "reset_and_validate_s={:.6}",
    result.started_at.duration_since(reset_start).as_secs_f64()
  );
  println!("kv_sync={}", if ranged { "ranged" } else { "full" });
  println!(
    "repeat={i} output_tokens={} ttft_s={:.6} wall_s={:.6} output_tok_s={:.6}",
    result.ids.len(),
    result.ttft.as_secs_f64(),
    result.wall.as_secs_f64(),
    result.output_rate().ok_or("Missing output rate")?
  );
  if let Some(rate) = result.post_first_rate() {
    println!("post_first_tok_s={rate:.6}");
  }
  println!("stop_reason={}", result.stop_reason.label());

  let mut ids = String::from("ids");
  for token in &result.ids {
    write!(&mut ids, " {token}")?;
  }
  println!("{ids}");
  Ok(())
}

pub(super) fn row_setup(
  profile: TextProfile,
  layers: usize,
  attention: AttentionMode,
  block_delta: bool,
  begin: Instant,
) {
  if matches!(
    attention,
    AttentionMode::Serial | AttentionMode::RetainedSerial
  ) {
    println!("attention_rows=1");
    if attention == AttentionMode::RetainedSerial {
      println!("attention_input_reuse=continuous");
    }
  } else if attention == AttentionMode::SeparateCurrent {
    println!("attention_reduction=separate_current");
  } else if attention == AttentionMode::RepeatCurrentKv {
    println!("attention_reduction=repeat_current_kv");
  }
  if block_delta {
    println!("delta_dispatch=block");
  }
  println!(
    "precision={} capacity={} layers={layers} prepare_s={:.6}",
    profile.precision.label(),
    profile.capacity,
    begin.elapsed().as_secs_f64()
  );
}

pub(super) fn comparison(
  generation: Generation,
  begin: Instant,
  second: Option<std::time::Duration>,
  reference: &mut Option<Vec<u32>>,
) -> Result<()> {
  report(1, &generation, begin, true)?;
  if let Some(wait) = second {
    println!("second_token_wait_s={:.6}", wait.as_secs_f64());
  }
  if let Some(ids) = reference {
    println!("ids_equal={}", generation.ids == *ids);
  } else {
    *reference = Some(generation.ids);
  }
  Ok(())
}
