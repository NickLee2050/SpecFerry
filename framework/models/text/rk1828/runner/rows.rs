//! Validate the row bank and the entire request list before starting preparation.
use super::deployment::{open_graphs, with_graphs, Manifest, Placement};
use super::{
  deployment::{check_handoff, check_owners},
  dialogue::DialogueOptions,
  stages,
};
use super::{replay, request_channel, results, Mode, RequestPlan, Result};
use specferry_inference::text::rk1828::{Precision, TextModel, TextProfile};
use specferry_rk1828::runtime::{package::requests, requests::RequestOptions};
use specferry_rk1828::text::qwen::{AttentionMode, QwenRows};
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

pub(super) fn attention_options(options: &[OsString]) -> (AttentionMode, &[OsString]) {
  match options {
    [flag, keep, rest @ ..]
      if flag == "--serial-attention" && keep == "--keep-attention-inputs" =>
    {
      (AttentionMode::RetainedSerial, rest)
    }
    [flag, rest @ ..] if flag == "--serial-attention" => (AttentionMode::Serial, rest),
    [flag, rest @ ..] if flag == "--separate-current" => (AttentionMode::SeparateCurrent, rest),
    [flag, rest @ ..] if flag == "--repeat-current-kv" => (AttentionMode::RepeatCurrentKv, rest),
    _ => (AttentionMode::Wide, options),
  }
}

pub(super) fn verify_attention(root: &Path, attention: AttentionMode) -> Result<()> {
  let repeat = specferry_rk1828::text::rows::repeat_layout(root)?;
  if repeat != (attention == AttentionMode::RepeatCurrentKv) {
    return Err("Qwen attention layout does not match the declared row bank".into());
  }
  Ok(())
}

struct Bank<'a> {
  profile: TextProfile,
  layers: usize,
  plan: Vec<Placement<'a>>,
  widths: Vec<usize>,
  attention: AttentionMode,
  block_delta: bool,
  trim_rows: bool,
}

impl<'a> Bank<'a> {
  fn parse<'b>(
    root: &Path,
    text: &'a str,
    replay: bool,
    options: &'b [OsString],
  ) -> Result<(Self, &'b [OsString])> {
    let manifest = Manifest::parse(text)?;
    let profile = manifest.profile;
    let model = profile.model;
    // Full deployments always contain the vocabulary head. Validate every entry
    // against the selected scope before opening any graph.
    let partial = replay && model == TextModel::Qwen35 && !manifest.has_heads();
    let layers = if partial {
      4
    } else {
      model.family().dimensions().layers
    };

    let (attention, options) = attention_options(options);
    verify_attention(root, attention)?;
    let (block_delta, options) = match options {
      [flag, rest @ ..] if flag == "--block-delta" => (true, rest),
      _ => (false, options),
    };

    let (trim_rows, options) = match options {
      [flag, rest @ ..] if flag == "--trim-rows" => {
        if model != TextModel::Qwen35
          || profile.precision != Precision::W4A16
          || profile.capacity != 2048
          || attention != AttentionMode::RepeatCurrentKv
        {
          return Err("--trim-rows requires Qwen3.5-9B W4A16 C2048 repeated KV".into());
        }
        (true, rest)
      }
      _ => (false, options),
    };
    let (mut widths, plan) = manifest.rows(layers)?;
    // Reuse an existing audited M1 run only when explicitly requested. The
    // chosen bank still opens the same graph set, including the M1 append.
    let options = match options {
      [flag, n] if replay && flag == "--tokens-per-pass" => {
        let m = n.to_str().ok_or("Invalid replay width")?.parse::<usize>()?;
        if !widths.contains(&m) {
          return Err("Replay width missing from this bank".into());
        }
        widths.retain(|&w| w == m);
        &options[..0]
      }
      _ if replay && !options.is_empty() => {
        return Err("Unexpected Qwen replay arguments".into());
      }
      _ => options,
    };

    Ok((
      Self {
        profile,
        layers,
        plan,
        widths,
        attention,
        block_delta,
        trim_rows,
      },
      options,
    ))
  }

  fn pipeline<'b>(
    &self,
    extra: &'b [OsString],
    checkpoint: bool,
  ) -> Result<(Option<DialogueOptions>, &'b [OsString])> {
    match extra {
      [flag, rest @ ..] if flag == "--pipeline" => {
        if !checkpoint
          || !self.block_delta
          || self.attention != AttentionMode::RepeatCurrentKv
          || self.layers != 32
        {
          return Err(
            "Pipeline requires M1/M128, --repeat-current-kv, --block-delta and --prefix-checkpoint"
              .into(),
          );
        }
        check_owners(&self.plan, self.layers)?;
        let (mut options, rest) = DialogueOptions::parse(rest, &self.widths)?;
        options.merge_trim_rows(self.trim_rows)?;
        check_handoff(&self.plan, self.layers, options.handoff)?;
        Ok((Some(options), rest))
      }
      _ => Ok((None, extra)),
    }
  }
}

enum Widths {
  Fixed(usize),
  PerRequest(Vec<usize>),
}

impl Widths {
  fn parse(
    extra: &[OsString],
    widths: &[usize],
    count: usize,
    limits: &RequestPlan,
  ) -> Result<Self> {
    match extra {
      [] => Ok(Self::Fixed(*widths.last().ok_or("Missing wide profile")?)),
      [flag, list] if flag == "--tokens-per-pass" => {
        let shape = list
          .to_str()
          .ok_or("Invalid shape")?
          .split(',')
          .map(str::parse::<usize>)
          .collect::<std::result::Result<Vec<_>, _>>()?;
        if shape.len() != count
          || shape.iter().any(|m| !widths.contains(m))
          || limits.count(count) != count
        {
          return Err("Each request needs one compiled width without duplicate screening".into());
        }
        Ok(Self::PerRequest(shape))
      }
      _ => Err("Unexpected Qwen generation arguments".into()),
    }
  }

  fn at(&self, index: usize) -> usize {
    match self {
      Self::Fixed(width) => *width,
      Self::PerRequest(widths) => widths[index],
    }
  }

  fn check_channel(&self, count: usize, width: usize) -> Result<()> {
    if count > 64 || (0..count).any(|i| self.at(i) != width) {
      return Err("Invalid stream width or more than 64 request slots".into());
    }
    Ok(())
  }
}

pub(super) fn run(
  root: &Path,
  file: &Path,
  replay: Option<&Path>,
  cap: usize,
  options: &[OsString],
) -> Result<()> {
  let (states_only, options) = match options {
    [flag, rest @ ..] if replay.is_some() && flag == "--states-only" => (true, rest),
    _ => (false, options),
  };

  let text = fs::read_to_string(root.join("rows.tsv"))?;
  let (bank, options) = Bank::parse(root, &text, replay.is_some(), options)?;
  let Bank {
    profile,
    layers,
    attention,
    block_delta,
    ..
  } = bank;
  let input = requests(file)?;
  let (extra, options) = RequestOptions::split(options)?;
  let limits = options.plan(&input, true, cap)?;
  let (checkpoint, extra) = match extra {
    [flag, rest @ ..] if flag == "--prefix-checkpoint" => (true, rest),
    _ => (false, extra),
  };
  let (pipeline, extra) = bank.pipeline(extra, checkpoint)?;
  let (stream, extra) = match extra {
    [flag, rest @ ..] if flag == "--request-channel" => {
      if replay.is_some()
        || profile.model != TextModel::Qwen35
        || profile.precision != Precision::W4A16
        || profile.capacity != 2048
      {
        return Err("Request channel requires the Qwen3.5-9B W4A16 C2048 bank".into());
      }
      (Some(request_channel::Controller::open(file)?), rest)
    }
    _ => (None, extra),
  };
  if checkpoint && stream.is_none() {
    return Err("Prefix checkpoints require a supervised history channel".into());
  }

  let shape = Widths::parse(extra, &bank.widths, input.len(), &limits)?;
  if stream.is_some() {
    let adaptive =
      pipeline.is_some() && matches!(bank.widths.as_slice(), [1, 32, 64] | [1, 16, 32, 64]);

    shape.check_channel(input.len(), if adaptive { 64 } else { 128 })?;
  }
  let policy = profile.model.generation_policy(profile.capacity)?;
  let cases = if let Some(dir) = replay {
    let cases = replay::cases(&input, dir, policy, states_only)?;
    fs::create_dir(dir)?;
    Some(cases)
  } else {
    // Row generation reserves space for every requested token, including the last.
    for (_, p, cap) in limits.scheduled(&input, cap) {
      policy.validate(p, Mode::Generate(cap))?;
      if cap > profile.capacity - p.len() {
        return Err("Request exceeds the context".into());
      }
    }
    None
  };
  let begin = Instant::now();

  let ready = || results::row_setup(profile, layers, attention, block_delta, begin);
  if let Some(pipeline) = pipeline {
    let controller = stream.ok_or("Qwen pipeline requires --request-channel")?;
    return stages::with_pipeline(
      root,
      &bank.plan,
      layers,
      profile.capacity,
      attention,
      stages::Load {
        heads: true,
        used_only: pipeline.load_used_only,
        short_history: pipeline.short_history,
        partition: pipeline.paired.then_some(stages::Partition {
          cards: 4,
          stages_per_card: 2,
        }),
      },
      |pipe| {
        pipeline.configure(pipe)?;
        let mut chat = pipe.dialogue()?;
        chat.split_prompt(pipeline.order)?;
        chat.checkpoint_policy(pipeline.checkpoint_block, pipeline.mutable_suffix)?;
        chat.adaptive_tails(pipeline.crossover);
        if pipeline.reset_policies.len() > input.len() {
          return Err("More reset policies than declared requests".into());
        }
        chat.plan_resets(pipeline.reset_policies)?;
        println!("pipeline_stages={}", if pipeline.paired { 8 } else { 4 });
        ready();
        controller.run(&mut chat, &input, &limits, cap, policy)
      },
    );
  }

  let graphs = open_graphs(root, &bank.plan, |_| true)?;
  with_graphs(graphs, |graphs| {
    let mut model = QwenRows::new(
      &root.join("m1"),
      profile.model,
      profile.capacity,
      0..layers,
      graphs,
    )?
    .with_attention(attention);
    if bank.trim_rows {
      model.trim_rows(true)?;
      println!("trim_rows=on");
    }
    if block_delta {
      model.use_block_delta()?;
    }
    if checkpoint {
      model.enable_prefix_checkpoint();
    }
    ready();
    if let Some(cases) = cases {
      replay::run(&mut model, &cases, &bank.widths, states_only)?;
    } else if let Some(controller) = stream {
      controller.run(&mut model, &input, &limits, cap, policy)?;
    } else {
      for (i, prompt, cap) in limits.scheduled(&input, cap) {
        let count = shape.at(i);
        let start = Instant::now();
        let (gen, u) = model.generate(prompt, cap, count, if count == 1 { 0 } else { 2 })?;
        request_channel::report_row(i + 1, prompt, count, &u);
        results::report(1, &gen, start, true)?;
      }
    }

    Ok(())
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn request_widths_preserve_slots_and_reject_screened_duplicates() {
    let options = ["--tokens-per-pass", "1,64,32"].map(OsString::from);
    let compiled = [1, 32, 64];
    let plan = RequestPlan::default();
    let selected = Widths::parse(&options, &compiled, 3, &plan).unwrap();
    assert_eq!(
      [selected.at(0), selected.at(1), selected.at(2)],
      [1, 64, 32]
    );
    assert!(selected.check_channel(3, 64).is_err());
    assert!(Widths::parse(&options, &compiled, 2, &plan).is_err());
    assert!(Widths::parse(&options, &[1, 64], 3, &plan).is_err());
    let (_, options_for_plan) = RequestOptions::split(&["--skip-duplicates".into()]).unwrap();
    let screened = options_for_plan
      .plan(&[vec![1], vec![2], vec![1]], true, 1)
      .unwrap();
    assert!(Widths::parse(&options, &compiled, 3, &screened).is_err());
    let fixed = Widths::parse(&[], &compiled, 3, &screened).unwrap();
    assert_eq!(fixed.at(2), 64);
    assert!(fixed.check_channel(64, 64).is_ok());
    assert!(fixed.check_channel(65, 64).is_err());
    assert!(fixed.check_channel(1, 128).is_err());
  }
}
