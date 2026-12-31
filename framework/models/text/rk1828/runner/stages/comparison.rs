//! Resolve comparison flags before loading graphs. Each schedule owns its worker
//! and KV settings so they cannot drift from the label or the reference reset.
use super::super::deployment::{check_handoff, check_owners, short_widths};
use super::super::dialogue::check_used_only;
use super::{AttentionMode, Order, Pipeline, Placement, Result, TextModel};
use specferry_rk1828::text::qwen::{stages::BlockKernel, Handoff};
use specferry_rk1828::text::DeltaTransfer;
use std::borrow::Cow;
use std::ffi::{OsStr, OsString};

/// Each entry specifies DeltaNet worker groups and threads per group.
type WorkerPlans = Vec<(usize, usize)>;

fn worker_plans(options: &[OsString]) -> Result<(WorkerPlans, &[OsString])> {
  let [key, list, rest @ ..] = options else {
    return Ok((vec![], options));
  };
  if key != "--delta-groups" {
    return Ok((vec![], options));
  }
  let mut plans = Vec::new();
  for item in list
    .to_str()
    .ok_or("Invalid worker configuration")?
    .split(',')
  {
    let (groups, threads) = item.split_once('x').ok_or("Expected GROUPSxTHREADS")?;
    let plan = (groups.parse()?, threads.parse()?);
    if !matches!(plan, (1..=4, 2 | 4)) || plan == (4, 4) || plans.contains(&plan) {
      return Err("Expected distinct DeltaNet schedules other than the 4x4 control".into());
    }
    plans.push(plan);
  }
  Ok((plans, rest))
}

fn trace_request<'a>(
  options: &'a [OsString],
  action: &OsStr,
) -> Result<(Option<usize>, &'a [OsString])> {
  match options {
    [rest @ .., flag, index]
      if flag == "--trace-at"
        && (action == "--generate"
          || action == "--generate-widths"
          || (action == "--audit-widths"
            && rest
              .first()
              .is_some_and(|key| key == "--compare-dispatch" || key == "--compare-routes"))) =>
    {
      let i = index.to_str().ok_or("Invalid trace index")?.parse()?;
      Ok((Some(i), rest))
    }
    _ => Ok((None, options)),
  }
}

fn dispatch_orders(args: &[OsString]) -> Result<Vec<(usize, Order)>> {
  match args {
    [] => Ok(vec![(64, Order::Half), (128, Order::Pipeline)]),
    [flag] if flag == "--dispatch64" => Ok(vec![(64, Order::Half)]),
    [flag] if flag == "--dispatch128" => Ok(vec![(128, Order::Pipeline)]),
    _ => Err("Use --compare-dispatch [--dispatch64|--dispatch128]".into()),
  }
}

fn comparison_handoff(
  options: &[OsString],
  kernel: Option<BlockKernel>,
) -> Result<(Handoff, &[OsString])> {
  match options {
    [key, rest @ ..] if key == "--compare-handoff" => Ok((Handoff::Adjacent, rest)),
    [key, rest @ ..] if key == "--compare-pairs" => {
      if kernel != Some(BlockKernel::Rows8) || !rest.is_empty() {
        return Err("Use --compare-rows --compare-pairs together without other options".into());
      }
      Ok((Handoff::Pairs, rest))
    }
    _ => Ok((Handoff::Separate, options)),
  }
}

fn row_block_schedules(handoff: bool) -> [(&'static str, Order, BlockKernel, Handoff); 4] {
  use BlockKernel::{Original, Rows8};
  use Handoff::{Adjacent, Adjacent64, Separate};
  if handoff {
    [
      ("pipeline", Order::Pipeline, Original, Separate),
      ("rows8-adjacent", Order::Pipeline, Rows8, Adjacent),
      ("m64-rows8", Order::Half, Rows8, Separate),
      ("m64-rows8-adjacent", Order::Half, Rows8, Adjacent64),
    ]
  } else {
    [
      ("pipeline", Order::Pipeline, Original, Separate),
      ("rows8", Order::Pipeline, Rows8, Separate),
      ("m64", Order::Half, Original, Separate),
      ("m64-rows8", Order::Half, Rows8, Separate),
    ]
  }
}

enum Experiment {
  Dispatch(Vec<(usize, Order)>),
  Routes(Vec<Route>),
  Tails {
    small: bool,
    skip16: bool,
    adaptive: bool,
  },
  Fit {
    refresh: bool,
  },
  RowBlocks {
    handoff: bool,
  },
  Kernel {
    kernel: BlockKernel,
    mode: Handoff,
  },
  Blocks,
  Handoff,
  Workers(WorkerPlans),
  SingleTail,
  Projection,
  Serial,
}

pub(super) struct Comparison {
  experiment: Experiment,
  pub trace_at: Option<usize>,
  pub audit_order: Option<[bool; 3]>,
  pub time_replay: bool,
  pub load_used_only: bool,
}

impl Comparison {
  pub(super) fn parse(
    action: &OsStr,
    layers: usize,
    attention: AttentionMode,
    options: &[OsString],
  ) -> Result<Self> {
    let (trace_at, options) = trace_request(options, action)?;
    if action == "--audit-widths" || action == "--generate-widths" {
      return Self::parse_widths(
        action == "--audit-widths",
        layers,
        attention,
        options,
        trace_at,
      );
    }
    let (time_replay, options) = match options {
      [key, rest @ ..] if key == "--time-replay" && action == "--audit" => (true, rest),
      _ => (false, options),
    };

    let (workers, options) = worker_plans(options)?;
    let (load_used_only, options) = match options {
      [rest @ .., flag] if flag == "--load-used-only" => (true, rest),
      _ => (false, options),
    };
    let (kernels, options) = match options {
      [key, rest @ ..] if key == "--compare-prefill" => (Some(BlockKernel::Stripe32), rest),
      [key, rest @ ..] if key == "--compare-rows" => (Some(BlockKernel::Rows8), rest),
      _ => (None, options),
    };
    let blocks = match options {
      [key] => key == "--compare-blocks",
      [key, flag] if kernels == Some(BlockKernel::Rows8) => {
        key == "--compare-blocks" && flag == "--compare-handoff"
      }
      _ => false,
    };
    let options = if blocks { &options[1..] } else { options };
    let (mode, options) = comparison_handoff(options, kernels)?;
    let handoff = mode != Handoff::Separate;
    let tail = matches!(options, [flag] if flag == "--m1-tail");
    // Use identical resident graphs in all four arms.
    let paired = handoff && kernels == Some(BlockKernel::Rows8);
    let paired_width = blocks && kernels == Some(BlockKernel::Rows8);
    if load_used_only && !(paired_width && handoff) {
      return Err("Use --load-used-only with the M64 Rows8 adjacent schedule".into());
    }
    let policies = [
      !workers.is_empty(),
      handoff && !paired,
      kernels.is_some(),
      blocks && !paired_width,
    ]
    .into_iter()
    .filter(|&flag| flag)
    .count();
    if policies > 1 || (policies > 0 && (tail || action == "--audit-projection")) {
      return Err("Change one scheduling policy at a time".into());
    }
    if kernels.is_some() && attention != AttentionMode::RepeatCurrentKv {
      return Err("Prefill comparison requires --repeat-current-kv".into());
    }
    if !(options.is_empty() || (tail && action != "--audit-projection" && trace_at.is_none())) {
      return Err("Unexpected options for Qwen stage execution".into());
    }
    if blocks && !load_used_only && trace_at.is_some() {
      return Err("Stage timing needs a single block width".into());
    }

    let experiment = if paired_width {
      Experiment::RowBlocks { handoff }
    } else if let Some(kernel) = kernels {
      Experiment::Kernel { kernel, mode }
    } else if blocks {
      Experiment::Blocks
    } else if handoff {
      Experiment::Handoff
    } else if !workers.is_empty() {
      Experiment::Workers(workers)
    } else if tail {
      Experiment::SingleTail
    } else if action == "--audit-projection" {
      Experiment::Projection
    } else {
      Experiment::Serial
    };
    Ok(Self {
      experiment,
      trace_at,
      audit_order: None,
      time_replay,
      load_used_only,
    })
  }

  fn parse_widths(
    audit: bool,
    layers: usize,
    attention: AttentionMode,
    options: &[OsString],
    trace_at: Option<usize>,
  ) -> Result<Self> {
    let (audit_order, options) = match options {
      [key, value, rest @ ..] if audit && key == "--audit-order" => {
        let sequence = match value.to_str() {
          Some("off-on-off") => [false, true, false],
          Some("on-off-on") => [true, false, true],
          _ => return Err("Expected off-on-off or on-off-on".into()),
        };
        (Some(sequence), rest)
      }
      _ => (None, options),
    };

    let (time_replay, options) = match options {
      [key, _, flag] if audit && key == "--compare-routes" && flag == "--state-only" => {
        (false, &options[..2])
      }
      _ => (true, options),
    };
    let (experiment, remaining) = match options {
      [key, list] if key == "--compare-routes" => {
        (Experiment::Routes(Route::parse(list)?), &[][..])
      }
      [flag, rest @ ..] if flag == "--compare-dispatch" => {
        (Experiment::Dispatch(dispatch_orders(rest)?), &[][..])
      }
      [flag] if flag == "--compare-small-tails" => (
        Experiment::Tails {
          small: true,
          skip16: false,
          adaptive: false,
        },
        &[][..],
      ),
      [flag, rest @ ..] if flag == "--compare-tails" => {
        let (skip16, rest) = match rest {
          [key, remaining @ ..] if key == "--skip16" => (true, remaining),
          _ => (false, rest),
        };
        let (adaptive, rest) = match rest {
          [key, remaining @ ..] if key == "--adaptive-widths" => (true, remaining),
          _ => (false, rest),
        };
        (
          Experiment::Tails {
            small: false,
            skip16,
            adaptive,
          },
          rest,
        )
      }
      [flag] if audit && flag == "--compare-refresh" => {
        (Experiment::Fit { refresh: true }, &[][..])
      }
      _ => (Experiment::Fit { refresh: false }, options),
    };
    if !time_replay && trace_at.is_some() {
      return Err("A state-only replay cannot trace a timed sample".into());
    }
    if audit_order.is_some()
      && (layers != 4 || !matches!(experiment, Experiment::Tails { adaptive: true, .. }))
    {
      return Err("Boundary audit requires a local four-layer adaptive bank".into());
    }
    if !remaining.is_empty()
      || (!audit && matches!(experiment, Experiment::Fit { .. }))
      || attention != AttentionMode::RepeatCurrentKv
    {
      return Err("Width comparison requires only --repeat-current-kv".into());
    }
    Ok(Self {
      experiment,
      trace_at,
      audit_order,
      time_replay,
      load_used_only: false,
    })
  }

  pub(super) fn widths(&self) -> bool {
    matches!(
      self.experiment,
      Experiment::Dispatch(_)
        | Experiment::Routes(_)
        | Experiment::Tails { .. }
        | Experiment::Fit { .. }
    )
  }

  pub(super) fn dispatch(&self) -> bool {
    matches!(self.experiment, Experiment::Dispatch(_))
  }

  pub(super) fn needs_pool(&self) -> bool {
    self.dispatch()
      || matches!(&self.experiment, Experiment::Routes(list) if list.iter().any(Route::shared))
  }

  pub(super) fn needs_short_history(&self) -> bool {
    matches!(&self.experiment, Experiment::Routes(list) if list.iter().any(|r|r.short))
  }

  pub(super) fn check_partition(&self) -> Result<()> {
    if matches!(&self.experiment, Experiment::Routes(list)
      if list.iter().all(|route| route.shape == "m64" && route.shared()))
    {
      return Ok(());
    }
    Err("Partition tests require shared M64 schedules".into())
  }

  pub(super) fn single_tail(&self) -> bool {
    matches!(self.experiment, Experiment::SingleTail)
  }

  pub(super) fn refresh_test(&self) -> bool {
    matches!(self.experiment, Experiment::Fit { refresh: true })
  }

  pub(super) fn validate_bank(
    &self,
    model: TextModel,
    widths: &[usize],
    plan: &[Placement<'_>],
    layers: usize,
  ) -> Result<()> {
    let supported = match &self.experiment {
      Experiment::Tails {
        small, adaptive, ..
      } => (!small || widths.contains(&8)) && (!adaptive || widths.contains(&128)),
      Experiment::Fit { .. } => widths.contains(&16),
      Experiment::Dispatch(_) => true,
      Experiment::Routes(routes) => {
        for route in routes {
          route.order(widths)?;
        }
        matches!(widths, [1, 32, 64] | [1, 32, 64, 128])
      }
      Experiment::Blocks | Experiment::RowBlocks { .. } => widths == [1, 64, 128],
      _ => widths == [1, 128],
    };
    if self.widths() && (!short_widths(widths) || !supported) {
      return Err("Unsupported tail bank".into());
    }
    if let Experiment::Dispatch(ref orders) = self.experiment {
      if orders.len() == 1 && !widths.contains(&orders[0].0) {
        return Err("Selected dispatch width is unavailable".into());
      }
    }
    if model != TextModel::Qwen35 || !supported {
      return Err("Qwen stages require M1 and M128, plus M64 for --compare-blocks".into());
    }
    check_owners(plan, layers)?;
    if self.load_used_only {
      check_used_only(widths, Order::Half)?;
    }
    match self.experiment {
      Experiment::RowBlocks { handoff: true } => {
        check_handoff(plan, layers, Handoff::Adjacent)?;
        check_handoff(plan, layers, Handoff::Adjacent64)
      }
      Experiment::Kernel { mode, .. } => check_handoff(plan, layers, mode),
      Experiment::Handoff => check_handoff(plan, layers, Handoff::Adjacent),
      _ if self.widths() => check_handoff(plan, layers, Handoff::AdjacentShort),
      _ => Ok(()),
    }
  }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Workers {
  Local(usize, usize, BlockKernel),
  Shared(BlockKernel),
  Priority(BlockKernel),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Route {
  shape: &'static str,
  dispatch: &'static str,
  trim: bool,
  refresh: bool,
  short: bool,
  workers: Workers,
}

impl Route {
  fn parse(list: &OsStr) -> Result<Vec<Self>> {
    use BlockKernel::{Rows8, Rows8Fused, Rows8Window};
    let mut routes = Vec::new();
    for item in list.to_str().ok_or("Invalid route list")?.split(',') {
      let short = item.ends_with("-short");
      let item = item.strip_suffix("-short").unwrap_or(item);
      let refresh = item.ends_with("-refresh");
      let item = item.strip_suffix("-refresh").unwrap_or(item);
      let plain = item.strip_suffix("-trim").unwrap_or(item);
      let trim = plain != item;
      let (shape, dispatch) = plain.split_once('-').ok_or("Expected WIDTH-DISPATCH")?;
      let shape = ["m32", "m64", "m128", "fit32", "cost"]
        .into_iter()
        .find(|&name| name == shape)
        .ok_or("Unknown route width")?;
      let (dispatch, workers) = match dispatch {
        "prefix" => ("prefix", Workers::Local(4, 4, Rows8)),
        "shared" => ("shared", Workers::Shared(Rows8)),
        "priority" => ("priority", Workers::Priority(Rows8)),
        "fused" => ("fused", Workers::Shared(Rows8Fused)),
        "window" => ("window", Workers::Shared(Rows8Window)),
        "split" if matches!(shape, "m64" | "cost") => ("split", Workers::Shared(Rows8Window)),
        "overlap" if matches!(shape, "m64" | "cost") => ("overlap", Workers::Shared(Rows8Window)),
        "priority-window" => ("priority-window", Workers::Priority(Rows8Window)),
        "local-fused" => ("local-fused", Workers::Local(4, 4, Rows8Fused)),
        "priority-fused" => ("priority-fused", Workers::Priority(Rows8Fused)),
        _ => return Err("Unknown Qwen worker policy".into()),
      };
      let route = Self {
        shape,
        dispatch,
        trim,
        refresh,
        short,
        workers,
      };
      if routes.contains(&route) {
        return Err("Repeated route".into());
      }
      routes.push(route);
    }
    Ok(routes)
  }

  fn shared(&self) -> bool {
    !matches!(self.workers, Workers::Local(..))
  }

  fn order(&self, widths: &[usize]) -> Result<Order> {
    match self.shape {
      "m32" if widths.contains(&32) => Ok(Order::Quarter),
      "m64" if widths.contains(&64) => Ok(Order::Half),
      "m128" if widths.contains(&128) => Ok(Order::Pipeline),
      "fit32" if widths.contains(&32) && widths.contains(&64) => Ok(Order::Fit32),
      "cost" => {
        let mut order = Order::cost(widths, self.shared())?;
        if let Order::Cost { short_history, .. } = &mut order {
          *short_history = self.short
            && self.trim
            && self.refresh
            && matches!(self.workers, Workers::Shared(BlockKernel::Rows8Window));
        }
        Ok(order)
      }
      _ => Err("Requested width is not resident".into()),
    }
  }
}

pub(super) struct Schedule {
  pub label: Cow<'static, str>,
  pub order: Order,
  workers: Option<Workers>,
  trim: Option<bool>,
  short: Option<bool>,
  transfer: DeltaTransfer,
  pub refresh: Option<bool>,
  handoff: Option<Handoff>,
}

impl Schedule {
  fn plain(label: impl Into<Cow<'static, str>>, order: Order) -> Self {
    Self {
      label: label.into(),
      order,
      workers: None,
      trim: None,
      short: None,
      transfer: DeltaTransfer::Whole,
      refresh: None,
      handoff: None,
    }
  }

  fn rows(
    label: impl Into<Cow<'static, str>>,
    order: Order,
    kernel: BlockKernel,
    refresh: Option<bool>,
    handoff: Option<Handoff>,
  ) -> Self {
    Self {
      workers: Some(Workers::Local(4, 4, kernel)),
      refresh,
      handoff,
      ..Self::plain(label, order)
    }
  }

  pub(super) fn shared(&self) -> bool {
    matches!(
      self.workers,
      Some(Workers::Shared(_) | Workers::Priority(_))
    )
  }

  pub(super) fn apply(&self, pipe: &Pipeline<'_>, request: usize, rows: usize) -> Result<()> {
    if let Some(mode) = self.handoff {
      pipe.handoff(mode)?;
    }
    match self.workers {
      Some(Workers::Shared(kernel)) => pipe.share_prefill_workers(kernel)?,
      Some(Workers::Priority(kernel)) => pipe.prioritize_prefill_workers(kernel)?,
      Some(Workers::Local(groups, threads, kernel)) => {
        pipe.prefill_workers(groups, threads, kernel)?
      }
      None => {}
    }
    if self.transfer != DeltaTransfer::Whole {
      pipe.delta_transfer(self.transfer)?;
    }
    if let Some(short) = self.short {
      pipe.short_history(short)?;
    }
    if let Some(trim) = self.trim {
      pipe.trim_rows(trim)?;
    }
    if let Some(refresh) = self.refresh {
      pipe.refresh_kv(refresh)?;
    }
    println!("request={request} schedule={} rows={rows}", self.label);
    Ok(())
  }
}

impl Comparison {
  pub(super) fn schedules(&self, widths: &[usize]) -> Result<Vec<Schedule>> {
    use BlockKernel::{Original, Rows8, Stripe32};
    let mut schedules = Vec::new();
    let adjacent = Some(Handoff::AdjacentShort);
    match self.experiment {
      Experiment::Routes(ref routes) => {
        for item in routes {
          let suffix = if item.trim { "-trim" } else { "" };
          let kv = if item.refresh { "-refresh" } else { "" };
          let short = if item.short { "-short" } else { "" };
          let label = format!("{}-{}{suffix}{kv}{short}", item.shape, item.dispatch);
          let order = item.order(widths)?;
          schedules.push(Schedule {
            workers: Some(item.workers),
            trim: Some(item.trim),
            short: Some(item.short),
            transfer: match item.dispatch {
              "split" => DeltaTransfer::Serial,
              "overlap" => DeltaTransfer::Overlap,
              _ => DeltaTransfer::Whole,
            },
            refresh: Some(item.refresh),
            handoff: adjacent,
            ..Schedule::plain(label, order)
          });
        }
      }
      Experiment::Dispatch(ref dispatch) => {
        for &(width, order) in dispatch {
          if !widths.contains(&width) {
            continue;
          }
          for (name, workers) in [
            ("prefix", Workers::Local(4, 4, Rows8)),
            ("shared", Workers::Shared(Rows8)),
          ] {
            schedules.push(Schedule {
              workers: Some(workers),
              refresh: Some(true),
              handoff: adjacent,
              ..Schedule::plain(format!("m{width}-{name}"), order)
            });
          }
        }
      }
      Experiment::Tails {
        small,
        skip16,
        adaptive,
      } => {
        for (label, order, required, enabled) in [
          ("m64-prefix", Order::Half, 64, true),
          ("fit32-prefix", Order::Fit32, 32, !small),
          ("fit64-prefix", Order::Fit64, 16, !small && !skip16),
          ("m128-prefix", Order::Pipeline, 128, true),
          ("adaptive-prefix", Order::Adaptive, 128, adaptive || small),
          ("small-prefix", Order::AdaptiveSmall, 8, small),
        ] {
          if enabled && widths.contains(&required) {
            schedules.push(Schedule::rows(label, order, Rows8, Some(true), adjacent));
          }
        }
      }
      Experiment::Fit {
        refresh: refresh_test,
      } => {
        for (label, order, refresh) in [
          ("m64", Order::Half, false),
          ("fit64", Order::Fit64, false),
          ("m64-prefix", Order::Half, true),
          ("fit64-prefix", Order::Fit64, true),
        ] {
          if refresh && !refresh_test {
            continue;
          }

          // The plain audit leaves KV refresh unchanged. The four-arm test
          // explicitly selects it on every request, including its controls.
          schedules.push(Schedule::rows(
            label,
            order,
            Rows8,
            refresh_test.then_some(refresh),
            adjacent,
          ));
        }
      }
      Experiment::RowBlocks { handoff } => {
        for (label, order, kernel, mode) in row_block_schedules(handoff) {
          if self.load_used_only && mode != Handoff::Adjacent64 {
            continue;
          }

          schedules.push(Schedule::rows(
            label,
            order,
            kernel,
            Some(false),
            handoff.then_some(mode),
          ));
        }
      }
      Experiment::Kernel { kernel, mode } => {
        let paired = mode != Handoff::Separate;
        let (single, second, combined) = if mode == Handoff::Pairs {
          ("rows8", "pairs", "rows8-pairs")
        } else if paired {
          ("rows8", "adjacent", "rows8-adjacent")
        } else if kernel == Stripe32 {
          ("stripe32", "refresh", "combined")
        } else {
          ("rows8", "refresh", "rows8-refresh")
        };
        for (label, strategy, enabled) in [
          ("pipeline", Original, false),
          (single, kernel, false),
          (second, Original, true),
          (combined, kernel, true),
        ] {
          let sharing = if enabled { mode } else { Handoff::Separate };

          schedules.push(Schedule::rows(
            label,
            Order::Pipeline,
            strategy,
            Some(enabled && !paired),
            paired.then_some(sharing),
          ));
        }
      }
      Experiment::Blocks => {
        for (label, order) in [
          ("pipeline", Order::Pipeline),
          ("m64", Order::Half),
          ("first64", Order::HalfFirst),
          ("last64", Order::HalfLast),
          ("ends64", Order::HalfEnds),
        ] {
          schedules.push(Schedule::plain(label, order));
        }
      }
      Experiment::Handoff => {
        for (label, kind) in [
          ("pipeline", Handoff::Separate),
          ("residual", Handoff::Residual),
          ("adjacent", Handoff::Adjacent),
        ] {
          schedules.push(Schedule {
            handoff: Some(kind),
            ..Schedule::plain(label, Order::Pipeline)
          });
        }
      }
      Experiment::Workers(ref workers) => {
        schedules.push(Schedule::rows(
          "pipeline",
          Order::Pipeline,
          Original,
          None,
          None,
        ));
        for &(groups, threads) in workers {
          let label = format!("pipeline-{groups}x{threads}");
          schedules.push(Schedule {
            workers: Some(Workers::Local(groups, threads, Original)),
            ..Schedule::plain(label, Order::Pipeline)
          });
        }
      }
      Experiment::SingleTail => {
        schedules.push(Schedule::plain("pipeline", Order::Pipeline));
        schedules.push(Schedule::plain("pipeline-m1", Order::PipelineTail));
      }
      Experiment::Projection => {
        schedules.push(Schedule::plain("serial", Order::Serial));
        schedules.push(Schedule::plain("projection", Order::Projection));
      }
      Experiment::Serial => {
        schedules.push(Schedule::plain("serial", Order::Serial));
        schedules.push(Schedule::plain("pipeline", Order::Pipeline));
      }
    }
    Ok(schedules)
  }
}
#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn shared_dispatch_is_an_independent_control_at_fixed_width() {
    let args = ["--compare-dispatch", "--dispatch64", "--trace-at", "1"].map(OsString::from);
    let (index, rest) = trace_request(&args, OsStr::new("--audit-widths")).unwrap();
    assert_eq!(index, Some(1));
    assert!(dispatch_orders(&rest[1..]).unwrap() == [(64, Order::Half)]);
    assert!(dispatch_orders(&[]).unwrap() == [(64, Order::Half), (128, Order::Pipeline)]);
    assert!(dispatch_orders(&["--dispatch128".into()]).unwrap() == [(128, Order::Pipeline)]);
    assert!(dispatch_orders(&["--compare-tails".into()]).is_err());
  }

  #[test]
  fn trace_index_does_not_change_the_loading_policy() {
    let opts = ["--load-used-only", "--trace-at", "3"].map(OsString::from);
    let (at, args) = trace_request(&opts, OsStr::new("--generate")).unwrap();
    assert_eq!((at, args), (Some(3), &opts[..1]));
    assert_eq!(trace_request(&opts, OsStr::new("--audit")).unwrap().0, None);
    let invalid = ["--trace-at", "-1"].map(OsString::from);
    assert!(trace_request(&invalid, OsStr::new("--generate")).is_err());
  }

  #[test]
  fn worker_controls_are_explicit_and_preserve_following_options() {
    let args = ["--delta-groups", "1x4,2x2", "--trace-at", "3"].map(OsString::from);
    let (plans, rest) = worker_plans(&args).unwrap();
    assert_eq!(plans, [(1, 4), (2, 2)]);
    assert_eq!(rest, &args[2..]);
    for invalid in ["", "2x3", "0x4", "1x4,1x4", "4x4"] {
      assert!(worker_plans(&["--delta-groups".into(), invalid.into()]).is_err());
    }
    let args = ["--compare-pairs", "--compare-handoff"].map(OsString::from);
    let rows = Some(BlockKernel::Rows8);
    assert!(comparison_handoff(&args[..1], None).is_err());
    assert!(comparison_handoff(&args[..1], Some(BlockKernel::Stripe32)).is_err());
    assert!(comparison_handoff(&args, rows).is_err());
    let (mode, rest) = comparison_handoff(&args[..1], rows).unwrap();
    assert!(mode == Handoff::Pairs && rest.is_empty());
  }

  fn compare(flags: &str) -> Comparison {
    let args: Vec<_> = flags.split_whitespace().map(OsString::from).collect();
    Comparison::parse(&args[0], 4, AttentionMode::RepeatCurrentKv, &args[1..]).unwrap()
  }

  fn labels(schedules: &[Schedule]) -> Vec<&str> {
    schedules.iter().map(|s| s.label.as_ref()).collect()
  }

  #[test]
  fn explicit_routes_share_the_dialogue_defaults_and_require_resident_graphs() {
    let cmp = compare("--audit-widths --compare-routes m64-prefix,cost-shared --state-only");
    assert!(!cmp.time_replay && cmp.needs_pool());
    let arms = cmp.schedules(&[1, 32, 64]).unwrap();
    assert_eq!(labels(&arms), ["m64-prefix", "cost-shared"]);
    assert!(!arms[0].shared() && arms[1].shared());
    assert!(arms.iter().all(|arm| arm.refresh == Some(false)));
    let trim = compare("--audit-widths --compare-routes m64-shared-trim,m64-shared");
    let pair = trim.schedules(&[1, 32, 64]).unwrap();
    assert_eq!(labels(&pair), ["m64-shared-trim", "m64-shared"]);
    assert_eq!((pair[0].trim, pair[1].trim), (Some(true), Some(false)));
    let narrow = compare("--audit-widths --compare-routes m32-shared");
    assert!(narrow.schedules(&[1, 32, 64]).unwrap()[0].order == Order::Quarter);
    let absent = compare("--audit-widths --compare-routes m128-shared");
    assert!(absent.schedules(&[1, 32, 64]).is_err());
    assert!(Route::parse(OsStr::new("m64-fused,m64-fused")).is_err());
    assert!(Route::parse(OsStr::new("m8-prefix")).is_err());
  }

  #[test]
  fn alternative_transfers_and_short_histories_do_not_leak_into_controls() {
    let cmp = compare(concat!(
      "--audit-widths --compare-routes ",
      "m64-overlap-trim-refresh-short,cost-split,m64-prefix"
    ));
    assert!(cmp.needs_short_history());
    let arms = cmp.schedules(&[1, 32, 64, 128]).unwrap();
    assert_eq!(
      labels(&arms),
      ["m64-overlap-trim-refresh-short", "cost-split", "m64-prefix"]
    );
    assert!(arms[0].transfer == DeltaTransfer::Overlap && arms[0].short == Some(true));
    assert!(arms[1].transfer == DeltaTransfer::Serial && arms[1].short == Some(false));
    assert!(arms[2].transfer == DeltaTransfer::Whole && arms[2].short == Some(false));
    assert!(Route::parse(OsStr::new("m128-overlap")).is_err());
  }

  #[test]
  fn only_shared_fixed_m64_accepts_paired_workers() {
    let paired = compare("--audit-widths --compare-routes m64-window-trim-refresh");
    paired.check_partition().unwrap();
    let arms = paired.schedules(&[1, 32, 64, 128]).unwrap();
    assert_eq!(labels(&arms), ["m64-window-trim-refresh"]);
    assert_eq!((arms[0].trim, arms[0].refresh), (Some(true), Some(true)));
    for label in [
      "m64-prefix",
      "cost-window",
      "m128-shared",
      "m64-shared,m32-shared",
    ] {
      assert!(compare(&format!("--audit-widths --compare-routes {label}"))
        .check_partition()
        .is_err());
    }
  }

  #[test]
  fn dispatch_controls_keep_workers_and_width_together() {
    let test = compare("--generate-widths --compare-dispatch");
    let all = test.schedules(&[1, 32, 64, 128]).unwrap();
    assert_eq!(
      labels(&all),
      ["m64-prefix", "m64-shared", "m128-prefix", "m128-shared"]
    );
    assert_eq!(
      all.iter().map(|s| s.shared()).collect::<Vec<_>>(),
      [false, true, false, true]
    );
    for (i, schedule) in all.iter().enumerate() {
      assert!(schedule.order == if i < 2 { Order::Half } else { Order::Pipeline });
      assert_eq!(schedule.refresh, Some(true));
      assert!(schedule.handoff == Some(Handoff::AdjacentShort));
    }
    assert_eq!(
      labels(&test.schedules(&[1, 32, 64]).unwrap()),
      ["m64-prefix", "m64-shared"]
    );
    let missing = compare("--generate-widths --compare-dispatch --dispatch128");
    assert!(missing
      .validate_bank(TextModel::Qwen35, &[1, 32, 64], &[], 4)
      .is_err());
  }

  #[test]
  fn refresh_is_explicit_only_in_the_four_arm_audit() {
    let widths = [1, 16, 32, 64, 128];
    let plain = compare("--audit-widths").schedules(&widths).unwrap();
    assert_eq!(labels(&plain), ["m64", "fit64"]);
    assert!(plain.iter().all(|s| s.refresh.is_none()));
    let all = compare("--audit-widths --compare-refresh")
      .schedules(&widths)
      .unwrap();
    assert_eq!(labels(&all), ["m64", "fit64", "m64-prefix", "fit64-prefix"]);
    assert_eq!(
      all.iter().map(|s| s.refresh).collect::<Vec<_>>(),
      [Some(false), Some(false), Some(true), Some(true)]
    );
  }

  #[test]
  fn selected_blocks_and_adaptive_tails_keep_the_original_order() {
    let rows =
      compare("--audit --compare-rows --compare-blocks --compare-handoff --load-used-only");
    let selected = rows.schedules(&[1, 64, 128]).unwrap();
    assert_eq!(labels(&selected), ["m64-rows8-adjacent"]);
    assert!(selected[0].handoff == Some(Handoff::Adjacent64));
    assert!(selected[0].workers == Some(Workers::Local(4, 4, BlockKernel::Rows8)));
    let tails =
      compare("--audit-widths --audit-order off-on-off --compare-tails --skip16 --adaptive-widths");
    assert_eq!(tails.audit_order, Some([false, true, false]));
    assert_eq!(
      labels(&tails.schedules(&[1, 16, 32, 64, 128]).unwrap()),
      [
        "m64-prefix",
        "fit32-prefix",
        "m128-prefix",
        "adaptive-prefix"
      ]
    );
    assert!(tails
      .validate_bank(TextModel::Qwen35, &[1, 16, 32, 64], &[], 4)
      .is_err());
  }
}
