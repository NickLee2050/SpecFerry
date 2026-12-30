//! One-token generation. Keep the comparison control local to each independent prompt.
use super::deployment::{check_owners, open_graphs, with_graphs, Manifest};
use super::report;
use specferry_rk1828::qwen4_delta::DeltaTeam;
use specferry_rk1828::runtime::{
  generation::Mode,
  package::{numbers, requests},
  requests::RequestOptions,
  Result,
};
use specferry_rk1828::text::gemma::{Gemma, Ports};
use specferry_rk1828::text::{QwenPipeline, Schedule, TextDecoder};
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunMode {
  Fixed(Schedule),
  CompareKv,
  CompareDelta,
  ComparePipeline,
}

impl RunMode {
  fn parse(value: Option<&OsString>) -> Result<Self> {
    use Schedule::*;
    Ok(
      match value
        .map(|s| s.to_str().ok_or("Invalid mode"))
        .transpose()?
      {
        None | Some("full") => Self::Fixed(Full),
        Some("--ranged-kv") => Self::Fixed(Ranged),
        Some("--parallel-delta") => Self::Fixed(Threaded),
        Some("--pipeline") => Self::Fixed(Pipeline),
        Some("--pipeline-delta") => Self::Fixed(PipelineDelta),
        Some("--compare-kv") => Self::CompareKv,
        Some("--compare-delta") => Self::CompareDelta,
        Some("--compare-pipeline") => Self::ComparePipeline,
        _ => return Err("Unknown generation mode".into()),
      },
    )
  }

  fn pipeline(self) -> bool {
    matches!(
      self,
      Self::Fixed(Schedule::Pipeline | Schedule::PipelineDelta) | Self::ComparePipeline
    )
  }

  fn threaded(self) -> bool {
    matches!(
      self,
      Self::Fixed(Schedule::Threaded | Schedule::PipelineDelta)
        | Self::CompareDelta
        | Self::ComparePipeline
    )
  }

  fn trials(
    self,
    repeats: usize,
    mut run: impl FnMut(usize, Schedule) -> Result<()>,
  ) -> Result<()> {
    use Schedule::*;
    let schedule = match self {
      Self::Fixed(schedule) => schedule,
      Self::CompareKv => {
        run(0, Full)?;
        Ranged
      }
      // Change one factor only. DeltaNet controls already use ranged KV.
      Self::CompareDelta => {
        run(0, Ranged)?;
        Threaded
      }
      Self::ComparePipeline => {
        let mut schedules = [Full, Ranged, Threaded, Pipeline, PipelineDelta];
        for i in 1..=repeats {
          for &schedule in &schedules {
            run(i, schedule)?;
          }
          schedules.reverse();
        }
        return Ok(());
      }
    };
    for i in 1..=repeats {
      run(i, schedule)?;
    }
    Ok(())
  }
}

enum Decoder<'a, 'g> {
  Serial(&'a mut TextDecoder<'g>, Option<&'a DeltaTeam>),
  Packed(&'a mut Gemma<'g>),
  Pipeline(&'a mut QwenPipeline<'g>),
}

impl Decoder<'_, '_> {
  fn request(
    &mut self,
    ids: &[u32],
    stop: &[u32],
    limit: usize,
    repeats: usize,
    mode: RunMode,
  ) -> Result<()> {
    let mut baseline = None;
    if let (Self::Pipeline(model), RunMode::ComparePipeline) = (&mut *self, mode) {
      let result = model.generate(ids, stop, limit, Schedule::Full)?;
      model.save_state()?;
      println!("warmup_full_s={:.6}", result.wall.as_secs_f64());
      baseline = Some(result.ids);
    }
    mode.trials(repeats, |i, schedule| {
      let ranged = schedule != Schedule::Full;
      let (result, start) = match self {
        Self::Serial(model, team) => {
          let workers = team.filter(|_| schedule == Schedule::Threaded);
          let start = Instant::now();
          let result = model.generate_with_team(ids, stop, limit, ranged, workers)?;
          println!("delta_threads={}", workers.map_or(1, DeltaTeam::threads));
          (result, start)
        }
        Self::Packed(model) => {
          let start = Instant::now();
          let (result, _) = model.generate(ids, Mode::Generate(limit), false, None)?;
          (result, start)
        }
        Self::Pipeline(model) => {
          let start = Instant::now();
          let result = model.generate(ids, stop, limit, schedule)?;
          println!("schedule={schedule:?}");
          (result, start)
        }
      };
      report(i, &result, start, ranged)?;
      if let Some(expected) = &baseline {
        if expected != &result.ids {
          return Err(
            match self {
              Self::Serial(..) => "Greedy output differs from the comparison control",
              Self::Packed(_) => "Packed M1 results changed after reset",
              Self::Pipeline(_) => "Pipeline output differs from the full KV control",
            }
            .into(),
          );
        }
        if let Self::Pipeline(model) = self {
          model.check_state()?;
          println!("final_state=exact");
        }
      } else if i == 0 || matches!(self, Self::Packed(_)) {
        baseline = Some(result.ids);
      }
      Ok(())
    })
  }
}

pub(super) fn run(args: &[OsString]) -> Result<()> {
  let (args, options) = RequestOptions::split(args)?;
  let multiple = args.last().is_some_and(|arg| arg == "--requests");
  let args = &args[..args.len() - usize::from(multiple)];
  if !(5..=6).contains(&args.len()) || args[4] != "--greedy" {
    return Err("Expected package, IDs, limit, repeats and --greedy".into());
  }

  let mode = RunMode::parse(args.get(5))?;
  let root = Path::new(&args[0]);
  let prompts = if multiple {
    requests(Path::new(&args[1]))?
  } else {
    vec![numbers::<u32>(&fs::read_to_string(&args[1])?)?]
  };
  let limit = args[2].to_str().ok_or("Invalid limit")?.parse()?;
  let repeats: usize = args[3].to_str().ok_or("Invalid repeat count")?.parse()?;
  let manifest = fs::read_to_string(root.join("placement.tsv"))?;
  let manifest = Manifest::parse(&manifest)?;
  let profile = manifest.profile;
  let model_type = profile.model;
  let capacity = profile.capacity;
  let precision = profile.precision.label();
  if profile.requires_packed_bank() && mode != RunMode::Fixed(Schedule::Ranged) {
    return Err("Packed M1 uses --ranged-kv".into());
  }
  if (mode.threaded() || mode.pipeline()) && !profile.supports_pipeline() {
    return Err("Parallel execution requires the Qwen3.5-9B package".into());
  }

  let policy = model_type.generation_policy(capacity)?;
  let limits = options.plan(&prompts, multiple, limit)?;
  limits.validate_generation(&prompts, limit, policy)?;
  if !(1..=4).contains(&repeats) {
    return Err("Expected 1 to 4 requests".into());
  }
  let input = if multiple {
    format!("requests={}", limits.count(prompts.len()))
  } else {
    format!("input_tokens={}", prompts[0].len())
  };
  let layout = match fs::read_to_string(root.join("layout")) {
    Ok(text) => Some(text),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
    Err(error) => return Err(error.into()),
  };

  let plan = manifest.single(layout.as_deref())?;
  let start = Instant::now();
  let team = DeltaTeam::for_decode(if mode.threaded() { 4 } else { 1 })?;
  let run = |mut decoder: Decoder<'_, '_>| -> Result<()> {
    println!(
      "precision={precision} capacity={capacity} {input} prepare_s={:.6}",
      start.elapsed().as_secs_f64()
    );
    if mode.pipeline() {
      println!(
        "pipeline_stages=4 available_delta_threads={}",
        team.as_ref().map_or(1, DeltaTeam::threads)
      );
    }
    for (trial, ids, limit) in limits.scheduled(&prompts, limit) {
      if multiple {
        println!("trial={trial} n={}", ids.len());
      }
      decoder.request(ids, model_type.stop_ids(), limit, repeats, mode)?;
    }
    Ok(())
  };
  if mode.pipeline() {
    check_owners(&plan, model_type.layer_count())?;
    let heads = open_graphs::<&str>(root, &plan, |g| g.name.starts_with("head"))?;
    return with_graphs(heads, |heads| {
      QwenPipeline::with_stages(
        root,
        capacity,
        [
          &heads["head0"],
          &heads["head1"],
          &heads["head2"],
          &heads["head3"],
        ],
        |stage| {
          open_graphs(root, &plan, |g| {
            g.card == stage && g.name.starts_with("layer-")
          })
        },
        team.as_ref(),
        |model| run(Decoder::Pipeline(model)),
      )
    });
  }
  let graphs = open_graphs::<&str>(root, &plan, |_| true)?;
  with_graphs(graphs, |graphs| {
    let lookup = |name: &str| {
      graphs
        .get(name)
        .ok_or_else(|| format!("Missing graph {name}").into())
    };
    if profile.requires_packed_bank() {
      let mut model = Gemma::new(root, capacity, Ports::Packed, lookup, None)?;
      run(Decoder::Packed(&mut model))
    } else {
      let mut model = TextDecoder::from_graphs(root, model_type, capacity, lookup)?;
      run(Decoder::Serial(&mut model, team.as_ref()))
    }
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use Schedule::*;

  #[test]
  fn comparison_controls_change_one_factor_and_reverse_each_pipeline_repeat() {
    for (flag, serial, first, second) in [
      ("--compare-kv", true, Full, Ranged),
      ("--compare-delta", true, Ranged, Threaded),
      ("--compare-pipeline", false, Full, PipelineDelta),
    ] {
      let mode = RunMode::parse(Some(&flag.into())).unwrap();
      assert_eq!(mode.pipeline(), !serial);
      assert_eq!(mode.threaded(), flag != "--compare-kv");
      let mut seen = Vec::new();
      mode
        .trials(2, |i, s| {
          seen.push((i, s));
          Ok(())
        })
        .unwrap();
      if serial {
        assert_eq!(seen, [(0, first), (1, second), (2, second)]);
      } else {
        assert_eq!(
          seen,
          [
            (1, Full),
            (1, Ranged),
            (1, Threaded),
            (1, Pipeline),
            (1, PipelineDelta),
            (2, PipelineDelta),
            (2, Pipeline),
            (2, Threaded),
            (2, Ranged),
            (2, Full),
          ]
        );
      }
    }
  }

  #[test]
  fn fixed_modes_never_add_a_control_and_stop_at_the_first_error() {
    for (flag, schedule) in [
      ("full", Full),
      ("--ranged-kv", Ranged),
      ("--parallel-delta", Threaded),
      ("--pipeline", Pipeline),
      ("--pipeline-delta", PipelineDelta),
    ] {
      let mode = RunMode::parse(Some(&flag.into())).unwrap();
      let mut seen = Vec::new();
      let result = mode.trials(4, |i, s| {
        seen.push((i, s));
        if i == 2 {
          return Err("stop".into());
        }
        Ok(())
      });
      assert!(result.is_err());
      assert_eq!(seen, [(1, schedule), (2, schedule)]);
    }
    assert!(RunMode::parse(Some(&"--unsupported".into())).is_err());
    assert!(RunMode::parse(None).unwrap() == RunMode::Fixed(Full));
  }
}
