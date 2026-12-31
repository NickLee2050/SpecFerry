//! The model stays loaded only for slots in one predeclared plan.
use super::{report, GenerationPolicy, Mode, RequestPlan, Result};
use specferry_inference::requests::channel::{Channel, Completed};
use specferry_rk1828::runtime::supervised_channel;
use specferry_rk1828::text::qwen::{DialogueModel, HistoryMode, Usage};
use std::{
  path::Path,
  time::{Duration, Instant},
};

pub(super) fn report_row(index: usize, prompt: &[u32], count: usize, u: &Usage) {
  println!(
    "request={index} input_tokens={} width={count}",
    prompt.len()
  );
  println!(
    "wide_blocks={} wide_rows={} single_rows={} decode_rows={} incremental_calls={}",
    u.wide_blocks, u.wide_rows, u.single_rows, u.decode_rows, u.incremental_updates
  );
  // Keep the requested planner width for existing readers. Report actual calls separately.
  if count == 128 {
    println!("m64_blocks={} m128_blocks={}", u.m64_blocks, u.m128_blocks);
  }
  if let Some(delay) = u.second_wait {
    println!("second_token_wait_s={:.7}", delay.as_secs_f64());
  }
}

pub(super) struct Controller<'a> {
  channel: Channel,
  dir: &'a Path,
  deadline: Instant,
}

impl<'a> Controller<'a> {
  pub(super) fn open(input: &'a Path) -> Result<Self> {
    let (channel, deadline) = supervised_channel()?;
    Ok(Self {
      channel,
      dir: input.parent().ok_or("Missing private request directory")?,
      deadline,
    })
  }

  pub(super) fn run(
    mut self,
    model: &mut impl DialogueModel,
    input: &[Vec<u32>],
    limits: &RequestPlan,
    max: usize,
    policy: GenerationPolicy<'_>,
  ) -> Result<()> {
    let remaining = self.deadline.saturating_duration_since(Instant::now());
    self
      .channel
      .timeout(remaining.max(Duration::from_secs(1)))?;
    self.channel.ready(remaining)?;
    let mut last = 0;
    let mut count = 0;
    loop {
      let left = self.deadline.saturating_duration_since(Instant::now());
      self.channel.timeout(left.max(Duration::from_millis(500)))?;
      let Some(step) = self.channel.next_step()? else {
        break;
      };
      let mode = step.validate(last, input, |i| limits.limit(i, max), policy)?;
      if self.deadline <= Instant::now() {
        return Err("Request budget expired".into());
      }
      let prime_start = Instant::now();
      if step.prime > 0 {
        model.turn(
          &step.input[..step.prime],
          Mode::Prefix,
          HistoryMode::Reset,
          false,
        )?;
      }
      let start = Instant::now();
      let (generation, usage) =
        model.turn(&step.input, Mode::Generate(step.cap), mode, step.trace)?;
      last = step.slot;
      count += 1;
      report_row(count, &step.input, 128, &usage);
      println!(
        "slot={} prime_s={:.7}",
        last,
        start.duration_since(prime_start).as_secs_f64()
      );
      usage.report_history();
      report(1, &generation, start, true)?;
      if step.snapshot {
        let start = Instant::now();
        model.save_state(&self.dir.join(format!("state-{last}")))?;
        println!("state_write_s={:.7}", start.elapsed().as_secs_f64());
      }
      self.channel.completed(&Completed {
        slot: last,
        stop: generation.stop_reason.label().into(),
        first: generation.ttft.as_secs_f64(),
        wall: generation.wall.as_secs_f64(),
        reused: usage.reused,
        singles: usage.single_rows,
        ids: generation.ids,
      })?;
    }
    Ok(())
  }
}
