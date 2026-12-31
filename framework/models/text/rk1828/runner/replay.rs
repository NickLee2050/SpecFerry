//! Replay a recorded prompt and an explicit append. Captures are diagnostic only.
use super::deployment::{with_graphs, Manifest};
use super::{GenerationPolicy, Mode, Result};
use specferry_inference::text::rk1828::TextModel;
use specferry_rk1828::text::qwen::{AttentionMode, QwenRows};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy)]
pub(super) struct ForcedPrompt<'a> {
  pub prompt: &'a [u32],
  pub append: u32,
}

impl<'a> ForcedPrompt<'a> {
  pub(super) fn validate(
    ids: &'a [u32],
    policy: GenerationPolicy<'_>,
    missing: &'static str,
  ) -> Result<Self> {
    let (append, prompt) = ids.split_last().ok_or(missing)?;
    policy.validate(prompt, Mode::Forced(std::slice::from_ref(append)))?;
    Ok(Self {
      prompt,
      append: *append,
    })
  }
}

pub(super) struct ReplayCase<'a> {
  input: ForcedPrompt<'a>,
  output: PathBuf,
}

// Validate the entire list before creating evidence or loading the first graph.
pub(super) fn cases<'a>(
  input: &'a [Vec<u32>],
  dir: &Path,
  policy: GenerationPolicy<'_>,
  states_only: bool,
) -> Result<Vec<ReplayCase<'a>>> {
  if input.is_empty() || (!states_only && input.len() != 1) || dir.try_exists()? {
    return Err("Replay needs a fresh directory and one input unless --states-only".into());
  }
  input
    .iter()
    .enumerate()
    .map(|(i, ids)| {
      Ok(ReplayCase {
        input: ForcedPrompt::validate(ids, policy, "Empty replay")?,
        output: if input.len() == 1 {
          dir.to_owned()
        } else {
          dir.join(format!("request-{:04}", i + 1))
        },
      })
    })
    .collect()
}

pub(super) fn run(
  model: &mut QwenRows<'_>,
  cases: &[ReplayCase<'_>],
  widths: &[usize],
  states_only: bool,
) -> Result<()> {
  for (index, case) in cases.iter().enumerate() {
    let ForcedPrompt { prompt, append } = case.input;
    if cases.len() > 1 {
      fs::create_dir(&case.output)?;
      println!("replay_request={} append_id={}", index + 1, append);
    }
    for &m in widths {
      let out = case.output.join(format!("m{m}"));
      fs::create_dir(&out)?;
      // replay clears history and resets all layers before each width. The
      // snapshot verifies the committed KV length before and after append.
      let (_, _, reference) = model.replay(prompt, append, m, Some(&out))?;
      if states_only {
        println!("rows={m} valid={} states_saved=true", prompt.len());
        continue;
      }
      for rep in 1..=2 {
        let (elapsed, first, hidden) = model.replay(prompt, append, m, None)?;
        println!(
          "rows={m} valid={} repeat={rep} prefill_s={:.7} append_s={:.7} identical={}",
          prompt.len(),
          elapsed.as_secs_f64(),
          first.as_secs_f64(),
          reference == hidden
        );
      }
    }
  }

  Ok(())
}

/// Compare a serial prefix with the same captured FP16 rows at a wider shape.
/// Files are evidence, so this path does not report generation timings.
pub(super) fn interval(
  root: &Path,
  first: usize,
  last: usize,
  input: &Path,
  count: usize,
  output: &Path,
  options: &[OsString],
) -> Result<()> {
  let serial_attention = matches!(options,[o] if o=="--serial-attention");
  let compare = matches!(options,[o] if o=="--compare-rows");
  if !(options.is_empty()
    || serial_attention
    || (compare && first == last && first != 8 && first % 4 != 3))
  {
    return Err("Expected one supported DeltaNet layer for --compare-rows".into());
  }
  let text = fs::read_to_string(root.join("rows.tsv"))?;
  let manifest = Manifest::parse(&text)?;
  let profile = manifest.profile;
  let model = profile.model;
  if model != TextModel::Qwen35Small
    || first > last
    || last >= model.family().dimensions().layers
    || output.exists()
    || !(1..=32).contains(&count)
  {
    return Err("Expected a Qwen3.5-0.8B interval, 1..32 repeats and a new output".into());
  }
  let (widths, plan) = manifest.rows(model.family().dimensions().layers)?;
  let layers = first..=last;
  let mut graphs = BTreeMap::new();
  fs::create_dir(output)?;

  for graph in plan {
    if let Some((_, path)) = graph.name.split_once("/layer-") {
      if layers.contains(&path[..2].parse()?) {
        graphs.insert(graph.name.to_owned(), graph.open(root)?);
      }
    }
  }
  with_graphs(graphs, |graphs| {
    let mut bank = QwenRows::new(
      &root.join("m1"),
      model,
      profile.capacity,
      first..last + 1,
      graphs,
    )?;
    let size = bank.captured_rows(input)?;
    if serial_attention {
      bank = bank.with_attention(AttentionMode::Serial);
      println!("attention_rows=1");
    }
    println!(
      "precision={} first={first} last={last} captured={size}",
      profile.precision.label()
    );
    let mut rows: Vec<u32> = (0..size as u32).collect();
    if compare {
      use specferry_rk1828::text::qwen::stages::BlockKernel;
      if widths != [1, 64] || size < 3 {
        return Err("Expected M1 and M64 with captured rows".into());
      }
      let candidates = [
        ("original", BlockKernel::Original),
        ("rows8", BlockKernel::Rows8),
      ];
      for iteration in 0..2 + count {
        if iteration == 1 {
          rows.rotate_left(1);
        }
        if iteration == 2 {
          rows.rotate_right(1);
        }
        let (append, prompt) = rows.split_last().ok_or("Empty capture")?;
        let audit = iteration < 2;
        for slot in 0..2 {
          let (label, kernel) = candidates[(slot + iteration) % 2];
          bank.set_prefill_kernel(kernel)?;
          let dir = output.join(format!("{label}-{iteration}"));
          if audit {
            fs::create_dir(&dir)?;
          }
          let (elapsed, duration, _) = bank.replay(prompt, *append, 64, audit.then_some(&dir))?;
          println!(
            "iteration={iteration} kernel={label} audit={audit} prefill_us={} append_us={}",
            elapsed.as_micros(),
            duration.as_micros()
          );
        }
      }

      return Ok(());
    }
    for width in widths {
      let rounds = if width == 1 { 1 } else { count };
      for step in 0..=rounds {
        let shift = step == rounds / 2 && rounds > 1 || rounds == 1 && step == 1;
        if shift {
          rows.rotate_left(1)
        }
        let dir = output.join(format!("m{width}-{step}"));
        fs::create_dir(&dir)?;
        let (append, prompt) = rows.split_last().ok_or("Empty capture")?;
        let _ = bank.replay(prompt, *append, width, Some(&dir))?;
        if shift {
          rows.rotate_right(1)
        }
        println!("width={width} step={step} shifted={shift}");
      }
    }

    Ok(())
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn forced_append_keeps_the_last_id_out_of_the_prompt() {
    let policy = GenerationPolicy::new(4, &[3], 4).unwrap();
    let case = ForcedPrompt::validate(&[0, 1, 2, 1], policy, "empty").unwrap();
    assert_eq!(case.prompt, &[0, 1, 2]);
    assert_eq!(case.append, 1);
    for bad in [&[][..], &[1], &[0, 3], &[0, 4], &[4, 1], &[0, 1, 2, 3, 0]] {
      assert!(ForcedPrompt::validate(bad, policy, "empty").is_err());
    }
  }
}
