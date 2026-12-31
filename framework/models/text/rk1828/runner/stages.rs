//! Load Qwen stages once, then run each fully validated request against the same bank.
use super::deployment::{open_graphs, shared_shapes, with_graphs, Manifest, Placement};
use super::replay::ForcedPrompt;
use super::rows::verify_attention;
use super::{results, GenerationPolicy, RequestPlan, Result};
use specferry_inference::text::rk1828::TextModel;
use specferry_rk1828::graph::Graph;
use specferry_rk1828::runtime::package::{requests, FOUR_CARD_ORDER};
use specferry_rk1828::text::qwen::{
  stages::{monotonic_us, Order, Pipeline},
  AttentionMode, HistoryShapes,
};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[path = "stages/comparison.rs"]
mod comparison;
use comparison::{Comparison, Schedule};
#[path = "stages/partition.rs"]
mod partition;
pub(super) use partition::Partition;

enum Batch<'a> {
  Generate {
    input: &'a [Vec<u32>],
    limit: usize,
  },
  Audit {
    input: Vec<ForcedPrompt<'a>>,
    output: &'a Path,
  },
}

impl<'a> Batch<'a> {
  fn validate(
    input: &'a [Vec<u32>],
    action: &OsStr,
    value: &'a OsStr,
    layers: usize,
    policy: GenerationPolicy<'_>,
    comparison: &Comparison,
  ) -> Result<Self> {
    if comparison.single_tail() {
      let appended = usize::from(action == "--audit");
      for request in input {
        let rows = request.len().saturating_sub(appended);
        if rows <= 128 || rows % 128 != 1 {
          return Err(
            "--m1-tail needs complete M128 blocks followed by a single prompt row".into(),
          );
        }
      }
    }
    if comparison
      .trace_at
      .is_some_and(|n| !(1..=input.len()).contains(&n))
    {
      return Err("Expected a one-based trace index within the request list".into());
    }

    if action == "--audit-widths" {
      if input.is_empty() {
        return Err("Missing width comparison requests".into());
      }
    } else if action == "--audit" || (action == "--audit-projection" && layers == 8) {
      if input.len() != 1 || input[0].len() < 2 {
        return Err("Audit requires one prompt followed by a forced ID".into());
      }
    } else if (action == "--generate" || action == "--generate-widths") && layers == 32 {
      let limit = value.to_str().ok_or("Invalid output limit")?.parse()?;
      RequestPlan::default().validate_generation(input, limit, policy)?;
      return Ok(Self::Generate { input, limit });
    } else {
      return Err("Use --audit OUTPUT or --generate MAX_NEW with a full bank".into());
    }
    let input = input
      .iter()
      .map(|ids| ForcedPrompt::validate(ids, policy, "Missing append ID"))
      .collect::<Result<Vec<_>>>()?;
    let output = Path::new(value);
    fs::create_dir(output)?;
    Ok(Self::Audit { input, output })
  }

  fn execute(
    self,
    pipe: &Pipeline<'_>,
    comparison: &Comparison,
    schedules: &[Schedule],
  ) -> Result<()> {
    match self {
      Self::Generate { input, limit } => {
        for (i, ids) in input.iter().enumerate() {
          let mut reference = None;
          for schedule in schedules {
            schedule.apply(pipe, i + 1, ids.len())?;
            // Compare host schedules only at the same graph width.
            if comparison.dispatch() && !schedule.shared() {
              reference = None;
            }
            let begin = Instant::now();
            let trace = comparison.trace_at == Some(i + 1);
            let (generation, second) = pipe.generate(ids, limit, schedule.order, trace)?;
            results::comparison(generation, begin, second, &mut reference)?;
          }
        }
      }
      Self::Audit { input, output } => {
        for (i, request) in input.into_iter().enumerate() {
          for schedule in schedules {
            schedule.apply(pipe, i + 1, request.prompt.len() + 1)?;
            audit(pipe, comparison, request, output, i + 1, schedule)?;
          }
          if comparison.refresh_test() {
            rotate_refresh(pipe, request, schedules)?;
          }
        }
      }
    }
    Ok(())
  }
}

fn audit(
  pipe: &Pipeline<'_>,
  comparison: &Comparison,
  request: ForcedPrompt<'_>,
  output: &Path,
  index: usize,
  schedule: &Schedule,
) -> Result<()> {
  let ForcedPrompt {
    prompt,
    append: token,
  } = request;
  let label = &schedule.label;
  let order = schedule.order;
  let out = if comparison.widths() {
    output.join(format!("{index}-{label}"))
  } else {
    output.join(label.as_ref())
  };
  fs::create_dir(&out)?;
  if let Some(sequence) = comparison.audit_order {
    for (n, save_layers) in sequence.into_iter().enumerate() {
      let dir = out.join(format!("sample-{}", n + 1));
      let elapsed = pipe.replay_boundaries(prompt, token, order, &dir, save_layers)?;
      println!(
        "boundary={} schedule={label} snapshot={save_layers} prefill_us={}",
        n + 1,
        elapsed.as_micros()
      );
    }
    return Ok(());
  }
  let elapsed = pipe.replay(prompt, token, order, Some(&out))?;
  println!("audit_s={:.6}", elapsed.as_secs_f64());
  if comparison.time_replay && !comparison.refresh_test() {
    // Replay without per-layer snapshot writes, with a fresh state each time.
    for sample in 1..=2 {
      if sample == 2 && comparison.trace_at == Some(index) {
        let elapsed = pipe.trace_replay(prompt, token, order)?;
        println!(
          "prompt={} schedule={label} traced_prefill_us={}",
          prompt.len(),
          elapsed.as_micros()
        );
      }
      let elapsed = pipe.replay(prompt, token, order, None)?;
      println!(
        "prompt={} schedule={label} sample={sample} prefill_us={}",
        prompt.len(),
        elapsed.as_micros()
      );
    }
  }

  Ok(())
}

// Rotate all four arms through every timing slot after the audited runs.
fn rotate_refresh(
  pipe: &Pipeline<'_>,
  request: ForcedPrompt<'_>,
  schedules: &[Schedule],
) -> Result<()> {
  let ForcedPrompt {
    prompt,
    append: token,
  } = request;
  let slots: &[Schedule; 4] = schedules
    .try_into()
    .map_err(|_| "Expected four KV refresh schedules")?;
  for sample in 0..4 {
    for offset in [0, 1, 3, 2] {
      let schedule = &slots[(sample + offset) % 4];
      let label = &schedule.label;
      pipe.refresh_kv(schedule.refresh.ok_or("Missing KV refresh policy")?)?;
      let elapsed = pipe.replay(prompt, token, schedule.order, None)?;
      println!(
        "prompt={} schedule={label} sample={} prefill_us={}",
        prompt.len(),
        sample + 1,
        elapsed.as_micros()
      );
    }
  }

  Ok(())
}

pub(super) fn run(
  root: &Path,
  file: &Path,
  layers: usize,
  action: &OsStr,
  value: &OsStr,
  attention: AttentionMode,
  options: &[OsString],
) -> Result<()> {
  let (partition, options) = Partition::parse(layers, action, options)?;
  let (six_shapes, options) = Partition::audit_options(action, options)?;
  let comparison = Comparison::parse(action, layers, attention, options)?;
  if six_shapes && partition.is_none() {
    return Err("Six-shape stages require an explicit partition".into());
  }
  if partition.is_some() {
    comparison.check_partition()?;
    if comparison.needs_short_history() != six_shapes {
      return Err("Short partition audits require --six-shape-stages".into());
    }
  }
  let spec = fs::read_to_string(root.join("rows.tsv"))?;
  let manifest = Manifest::parse(&spec)?;
  let profile = manifest.profile;
  let (widths, plan) = manifest.rows(layers)?;
  if six_shapes && (widths != [1, 32, 64, 128] || profile.capacity != 2048) {
    return Err("Six-shape stages require the full M1/32/64/128 C2048 bank".into());
  }
  comparison.validate_bank(profile.model, &widths, &plan, layers)?;
  verify_attention(root, attention)?;
  let input = requests(file)?;
  let policy = profile.model.generation_policy(profile.capacity)?;
  let batch = Batch::validate(&input, action, value, layers, policy, &comparison)?;
  let open_us = monotonic_us()?;
  let begin = Instant::now();
  with_pipeline(
    root,
    &plan,
    layers,
    profile.capacity,
    attention,
    Load {
      heads: matches!(batch, Batch::Generate { .. }),
      used_only: comparison.load_used_only,
      short_history: comparison.needs_short_history(),
      partition,
    },
    |pipe| {
      println!("phase=load start_us={open_us} end_us={}", monotonic_us()?);
      if comparison.needs_pool() {
        pipe.prepare_dispatch()?;
      }
      println!(
        "layers={} prepare_s={:.6}",
        partition.map_or(layers, |p| p.cards * 8),
        begin.elapsed().as_secs_f64()
      );

      let schedules = comparison.schedules(&widths)?;
      batch.execute(pipe, &comparison, &schedules)
    },
  )
}

pub(super) struct Load {
  pub heads: bool,
  pub used_only: bool,
  pub short_history: bool,
  pub partition: Option<Partition>,
}

pub(super) fn with_pipeline(
  root: &Path,
  plan: &[Placement<'_>],
  layers: usize,
  capacity: usize,
  attention: AttentionMode,
  load: Load,
  run: impl FnOnce(&mut Pipeline<'_>) -> Result<()>,
) -> Result<()> {
  let mut shared = if root.join("multi").is_dir() {
    if attention != AttentionMode::RepeatCurrentKv || load.used_only {
      return Err("Shared widths require repeated KV and all declared graphs".into());
    }
    shared_shapes(plan)?
  } else {
    BTreeMap::new()
  };
  let sidecar = root.join("extra-histories.tsv");
  let profiles = if sidecar.try_exists()? {
    if shared.is_empty() || (load.partition.is_some() && (load.heads || !load.short_history)) {
      return Err("Partitioned short histories require an explicit shared-bank audit".into());
    }
    let shapes = HistoryShapes::parse(&fs::read_to_string(sidecar)?, capacity, layers)?;
    for (i, variants) in shapes.layers() {
      if load.partition.is_some()
        && variants
          .iter()
          .copied()
          .ne([(32, 512), (64, 512), (128, 512)])
      {
        return Err("Partitioned attention needs all three C512 history shapes".into());
      }
      let key = format!("layer-{i:02}/attention");
      let (_, count) = shared
        .get_mut(key.as_str())
        .ok_or("Missing attention graph")?;
      for (m, _) in variants {
        let row = format!("m{m}/{key}");
        if !plan.iter().any(|entry| entry.name == row) {
          return Err("No full-width counterpart for short attention input".into());
        }
      }
      *count += variants.len();
    }
    Some(shapes)
  } else {
    if load.short_history {
      return Err("Short history requested without an extra history table".into());
    }
    None
  };
  if let Some(p) = load.partition {
    if layers != 32 || shared.is_empty() || (load.heads && p.cards != 4) {
      return Err("Partitioning requires a full shared bank and four cards for generation".into());
    }
    p.verify(plan)?;
    println!(
      "active_cards={} stages_per_card={}",
      p.cards, p.stages_per_card
    );
  }
  let owns = |item: &Placement<'_>, index: usize| -> Result<bool> {
    Ok(match load.partition {
      Some(p) => p.owner(item)? == index,
      None => item.card == index,
    })
  };
  let heads = open_graphs::<&str>(root, plan, |g| load.heads && g.name.starts_with("m1/head"))?;
  with_graphs(heads, |heads| {
    let refs = heads.values().collect::<Vec<_>>();
    let skip = |key: &str| load.used_only && key.starts_with("m128/");
    let open_stage = |index| -> Result<_> {
      let mut graphs = BTreeMap::new();
      let opened = (|| -> Result<()> {
        for &(item, shapes) in shared.values() {
          if owns(&item, index)? {
            let key = format!("multi/{}", item.name);
            let (inputs, outputs) = item.ports;
            let graph = Graph::open_multi(
              OsStr::new(FOUR_CARD_ORDER[item.card]),
              &root.join(&key),
              inputs,
              outputs,
              item.core,
              shapes,
            )?;
            graphs.insert(key, graph);
          }
        }
        for item in plan {
          let key = item.name;
          if key.contains("/layer-")
            && owns(item, index)?
            && !skip(key)
            && (shared.is_empty() || key.starts_with("m1/"))
          {
            graphs.insert(key.to_owned(), item.open(root)?);
          }
        }
        Ok(())
      })();
      if let Err(error) = opened {
        return with_graphs(graphs, |_| Err(error));
      }
      Ok(graphs)
    };
    let execute = |pipe: &mut Pipeline<'_>| {
      if let Some(profiles) = profiles {
        pipe.history_shapes(profiles)?;
      }
      if load.used_only {
        let skipped = plan.iter().filter(|row| skip(row.name)).count();
        println!("skipped_m128_graphs={skipped}");
      }
      run(pipe)
    };
    let m1 = root.join("m1");
    if let Some(p) = load.partition {
      if load.short_history {
        return Pipeline::audit_six_shapes(&m1, p.cards * 8, p.stage_layers(), open_stage, execute);
      }
      Pipeline::partitioned(
        &m1,
        (p.cards * 8, p.stage_layers()),
        capacity,
        attention,
        &refs,
        open_stage,
        execute,
      )
    } else {
      Pipeline::run(&m1, layers, capacity, attention, &refs, open_stage, execute)
    }
  })
}
