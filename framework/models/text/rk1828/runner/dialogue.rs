//! Qwen conversation flags are resolved against the resident width bank.
use super::deployment::short_widths;
use specferry_rk1828::runtime::Result;
use specferry_rk1828::text::qwen::{
  stages::{BlockKernel, Order, Pipeline},
  Handoff,
};
use specferry_rk1828::text::DeltaTransfer;
use std::ffi::OsString;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dispatch {
  Local,
  Shared,
  Priority,
}

pub(super) struct DialogueOptions {
  kernel: BlockKernel,
  transfer: DeltaTransfer,
  dispatch: Dispatch,
  refresh: bool,
  trim_rows: bool,
  pub short_history: bool,
  pub paired: bool,
  pub checkpoint_block: usize,
  pub mutable_suffix: usize,
  pub order: Order,
  pub crossover: Option<usize>,
  pub handoff: Handoff,
  pub load_used_only: bool,
  pub reset_policies: Vec<Order>,
}

pub(super) fn check_used_only(widths: &[usize], order: Order) -> Result<()> {
  if widths != [1, 64, 128] || order != Order::Half {
    return Err("--load-used-only requires an all-M64 prompt and M1/M64/M128 bank".into());
  }
  Ok(())
}

impl DialogueOptions {
  pub(super) fn parse<'a>(
    args: &'a [OsString],
    widths: &[usize],
  ) -> Result<(Self, &'a [OsString])> {
    let mut flags = Self {
      kernel: BlockKernel::Original,
      transfer: DeltaTransfer::Whole,
      dispatch: Dispatch::Local,
      refresh: false,
      trim_rows: false,
      short_history: false,
      paired: false,
      checkpoint_block: 128,
      mutable_suffix: 1,
      order: Order::Pipeline,
      crossover: None,
      handoff: Handoff::Separate,
      load_used_only: false,
      reset_policies: Vec::new(),
    };
    let mut options = args;
    let mut checkpoint = None;
    let mut suffix = None;
    while let [key, rest @ ..] = options {
      match key.to_str() {
        Some("--stripe32") if flags.kernel == BlockKernel::Original => {
          flags.kernel = BlockKernel::Stripe32
        }
        Some("--rows8") if flags.kernel == BlockKernel::Original => {
          flags.kernel = BlockKernel::Rows8
        }
        Some("--rows8-window") if flags.kernel == BlockKernel::Original => {
          flags.kernel = BlockKernel::Rows8Window
        }
        Some("--stages-per-card") if !flags.paired => {
          let [count, remaining @ ..] = rest else {
            return Err("Missing number of stages per card".into());
          };
          if count != "2" {
            return Err("Only two stages per card are optional in dialogue mode".into());
          }
          flags.paired = true;
          options = remaining;
          continue;
        }
        Some("--rows8-fused") if flags.kernel == BlockKernel::Original => {
          flags.kernel = BlockKernel::Rows8Fused
        }
        Some("--shared-dispatch") if flags.dispatch == Dispatch::Local => {
          flags.dispatch = Dispatch::Shared
        }
        Some("--priority-dispatch") if flags.dispatch == Dispatch::Local => {
          flags.dispatch = Dispatch::Priority
        }
        Some("--refresh-kv") if !flags.refresh => flags.refresh = true,
        Some("--short-history") if !flags.short_history => flags.short_history = true,
        Some("--delta-transfer") if flags.transfer == DeltaTransfer::Whole => {
          let [mode, remaining @ ..] = rest else {
            return Err("Missing transfer mode".into());
          };
          flags.transfer = match mode.to_str() {
            Some("split") => DeltaTransfer::Serial,
            Some("overlap") => DeltaTransfer::Overlap,
            _ => return Err("Expected --delta-transfer split or overlap".into()),
          };
          options = remaining;
          continue;
        }
        Some("--trim-rows") if !flags.trim_rows => flags.trim_rows = true,
        Some("--reset-policies") if flags.reset_policies.is_empty() => {
          let [plan, remaining @ ..] = rest else {
            return Err("Missing reset policies".into());
          };
          for name in plan.to_str().ok_or("Invalid reset policies")?.split(',') {
            flags.reset_policies.push(match name {
              "all64" => Order::Half,
              "adaptive" => Order::Adaptive,
              _ => return Err("Expected all64 or adaptive for each reset".into()),
            });
          }
          options = remaining;
          continue;
        }
        Some("--load-used-only") if !flags.load_used_only => flags.load_used_only = true,
        Some("--all32") if flags.order == Order::Pipeline => flags.order = Order::Quarter,
        Some("--all64") if flags.order == Order::Pipeline => flags.order = Order::Half,
        Some("--cost-widths") if flags.order == Order::Pipeline => {
          flags.order = Order::cost(widths, false)?;
        }
        Some("--fit32") if flags.order == Order::Pipeline => flags.order = Order::Fit32,
        Some("--adaptive-widths") if flags.order == Order::Pipeline => {
          flags.order = Order::Adaptive
        }
        Some("--adaptive-small") if flags.order == Order::Pipeline => {
          flags.order = Order::AdaptiveSmall
        }
        Some("--fit64") if flags.order == Order::Pipeline => flags.order = Order::Fit64,
        Some("--first64") if flags.order == Order::Pipeline => flags.order = Order::HalfFirst,
        Some("--tail64") if flags.order == Order::Pipeline => flags.order = Order::HalfLast,
        Some("--first64") if flags.order == Order::HalfLast => flags.order = Order::HalfEnds,
        Some("--tail64") if flags.order == Order::HalfFirst => flags.order = Order::HalfEnds,
        Some("--adjacent") if flags.handoff == Handoff::Separate => {
          flags.handoff = Handoff::Adjacent
        }
        Some("--residual") if flags.handoff == Handoff::Separate => {
          flags.handoff = Handoff::Residual
        }
        Some("--adaptive-tails") if flags.crossover.is_none() => {
          let [limit, remaining @ ..] = rest else {
            return Err("Missing crossover".into());
          };
          flags.crossover = Some(
            limit
              .to_str()
              .and_then(|x| x.parse().ok())
              .filter(|n| (1..=12).contains(n))
              .ok_or("Expected --adaptive-tails 1..12")?,
          );
          options = remaining;
          continue;
        }
        Some("--checkpoint-block" | "--mutable-suffix") => {
          let [number, remaining @ ..] = rest else {
            return Err("Missing checkpoint argument".into());
          };
          let target = if key == "--checkpoint-block" {
            &mut checkpoint
          } else {
            &mut suffix
          };
          let value = number
            .to_str()
            .ok_or("Invalid checkpoint argument")?
            .parse::<usize>()?;
          if target.replace(value).is_some() {
            return Err("Duplicate checkpoint option".into());
          }
          options = remaining;
          continue;
        }
        Some("--request-channel") => break,
        _ => return Err("Unexpected or duplicate pipeline control".into()),
      }
      options = rest;
    }
    if checkpoint.is_some() || suffix.is_some() {
      flags.checkpoint_block = checkpoint.unwrap_or(128);
      flags.mutable_suffix = suffix.unwrap_or(1);
      if !matches!(flags.checkpoint_block, 64 | 128)
        || !(1..=flags.checkpoint_block).contains(&flags.mutable_suffix)
        || !matches!(
          flags.order,
          Order::Cost { .. } | Order::Half | Order::Quarter
        )
        || flags.crossover.is_some()
        || !flags.reset_policies.is_empty()
      {
        return Err("Use M32/M64 or cost routing with a 64/128 checkpoint and valid suffix".into());
      }
    }
    if flags.transfer != DeltaTransfer::Whole
      && (flags.kernel != BlockKernel::Rows8Window
        || flags.dispatch != Dispatch::Shared
        || !matches!(flags.order, Order::Half | Order::Cost { .. }))
    {
      return Err("Split transfer requires shared Rows8Window and M64 or cost routing".into());
    }
    if flags.short_history && (flags.paired || flags.load_used_only || widths != [1, 32, 64, 128]) {
      return Err("Short attention histories require the full shared bank".into());
    }
    if flags.paired
      && (widths != [1, 32, 64, 128]
        || flags.dispatch == Dispatch::Local
        || flags.order != Order::Half
        || flags.crossover.is_some()
        || !flags.reset_policies.is_empty()
        || flags.load_used_only)
    {
      return Err(
        "Two stages per card require the shared bank, shared dispatch and --all64".into(),
      );
    }
    if flags.dispatch != Dispatch::Local
      && !matches!(
        flags.kernel,
        BlockKernel::Rows8 | BlockKernel::Rows8Fused | BlockKernel::Rows8Window
      )
    {
      return Err("Shared dispatch requires an eight-row kernel".into());
    }
    if let Order::Cost { shared, .. } = &mut flags.order {
      if flags.crossover.is_some() || !flags.reset_policies.is_empty() {
        return Err("Cost selection owns the complete prompt and tail".into());
      }
      *shared = flags.dispatch != Dispatch::Local;
    }
    if flags.load_used_only {
      check_used_only(widths, flags.order)?;
    }
    let short = short_widths(widths);
    if !flags.reset_policies.is_empty()
      && (flags.order != Order::Adaptive || flags.crossover.is_some() || !short)
    {
      return Err("Changing reset policies requires a shared adaptive-width deployment".into());
    }
    let supported = match flags.order {
      Order::Fit64 => short && widths.contains(&16),
      Order::Fit32 | Order::Quarter => short,
      Order::Adaptive => short && widths.contains(&128),
      Order::AdaptiveSmall => short && widths.contains(&8),
      Order::Cost { .. } => short || widths == [1, 64, 128],
      Order::Half => short || widths == [1, 64, 128],
      Order::Pipeline => {
        matches!(widths, [1, 128] | [1, 64, 128]) || (short && widths.contains(&128))
      }
      _ => widths == [1, 64, 128],
    };
    if !supported {
      return Err("Missing or incompatible widths for this pipeline policy".into());
    }
    if (short && flags.order != Order::Pipeline) || flags.order == Order::Half {
      match flags.handoff {
        Handoff::Adjacent if short => flags.handoff = Handoff::AdjacentShort,
        Handoff::Adjacent => flags.handoff = Handoff::Adjacent64,
        Handoff::Residual => return Err("Residual sharing requires an active M128 graph".into()),
        _ => {}
      }
    }
    Ok((flags, options))
  }

  // --trim-rows may be given on the row bank or on the dialogue. Only select
  // the measured short-history costs once both sets of flags are resolved.
  pub(super) fn merge_trim_rows(&mut self, bank_trim: bool) -> Result<()> {
    if self.trim_rows && bank_trim {
      return Err("Duplicate --trim-rows".into());
    }
    self.trim_rows |= bank_trim;
    if let Order::Cost {
      shared,
      short_history,
      ..
    } = &mut self.order
    {
      *short_history = self.short_history
        && self.trim_rows
        && self.refresh
        && self.kernel == BlockKernel::Rows8Window
        && *shared;
    }
    Ok(())
  }

  pub(super) fn configure(&self, pipe: &mut Pipeline<'_>) -> Result<()> {
    if (self.checkpoint_block, self.mutable_suffix) != (128, 1) {
      println!(
        "checkpoint_block={} mutable_suffix={}",
        self.checkpoint_block, self.mutable_suffix
      );
    }
    if self.short_history {
      pipe.short_history(true)?;
      println!("short_history=on");
    }
    if self.trim_rows {
      pipe.trim_rows(true)?;
      println!("trim_rows=on");
    }
    if self.refresh {
      pipe.refresh_kv(true)?;
      println!("refresh_kv=on");
    }
    if self.dispatch != Dispatch::Local {
      pipe.prepare_dispatch()?;
    }
    match self.dispatch {
      Dispatch::Local if self.kernel != BlockKernel::Original => {
        pipe.prefill_workers(4, 4, self.kernel)?;
      }
      Dispatch::Local => {}
      Dispatch::Shared => {
        pipe.share_prefill_workers(self.kernel)?;
        println!("delta_dispatch=shared");
      }
      Dispatch::Priority => {
        pipe.prioritize_prefill_workers(self.kernel)?;
        println!("delta_dispatch=priority");
      }
    }
    if self.transfer != DeltaTransfer::Whole {
      pipe.delta_transfer(self.transfer)?;
      let name = if self.transfer == DeltaTransfer::Serial {
        "split"
      } else {
        "overlap"
      };
      println!("delta_transfer={name}");
    }
    match self.kernel {
      BlockKernel::Original => {}
      BlockKernel::Stripe32 => println!("delta_stripe32=on"),
      BlockKernel::Rows8 => println!("delta_rows8=on"),
      BlockKernel::Rows8Window => println!("delta_rows8_window=on"),
      BlockKernel::Rows8Fused => println!("delta_rows8_fused=on"),
    }
    if self.handoff != Handoff::Separate {
      pipe.handoff(self.handoff)?;
      let label = if matches!(
        self.handoff,
        Handoff::Adjacent | Handoff::Adjacent64 | Handoff::AdjacentShort
      ) {
        "adjacent"
      } else {
        "residual"
      };
      println!("handoff={label}");
    }
    if self.order == Order::Quarter {
      println!("all32=on");
    }
    if self.order == Order::Half {
      println!("all64=on");
    }
    if self.order == Order::Fit32 {
      println!("fit32=on");
    }
    if matches!(self.order, Order::Cost { .. }) {
      println!("cost_widths=on");
    }
    if self.order == Order::Adaptive && self.reset_policies.is_empty() {
      println!("adaptive_widths=on");
    }
    if self.order == Order::AdaptiveSmall {
      println!("adaptive_small=on");
    }
    if self.order == Order::Fit64 {
      println!("fit64=on");
    }
    if matches!(self.order, Order::HalfFirst | Order::HalfEnds) {
      println!("first64=on");
    }
    if matches!(self.order, Order::HalfLast | Order::HalfEnds) {
      println!("tail64=on");
    }
    if let Some(n) = self.crossover {
      println!("adaptive_tails={n}");
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn trim_rows_is_independent_of_dispatch_and_width() {
    let widths = [1, 32, 64, 128];
    for shape in ["--all32", "--all64", "--fit32", "--cost-widths"] {
      let args = [
        shape,
        "--trim-rows",
        "--rows8",
        "--shared-dispatch",
        "--request-channel",
      ]
      .map(OsString::from);
      let (options, rest) = DialogueOptions::parse(&args, &widths).unwrap();
      assert!(options.trim_rows);
      assert_eq!(rest, &args[4..]);
    }
    let duplicate = ["--trim-rows", "--trim-rows"].map(OsString::from);
    assert!(DialogueOptions::parse(&duplicate, &widths).is_err());
  }

  #[test]
  fn fixed_m32_requires_a_short_bank_and_keeps_m64_only_controls_disabled() {
    let args = [
      "--all32",
      "--rows8-window",
      "--shared-dispatch",
      "--refresh-kv",
      "--trim-rows",
      "--short-history",
      "--adjacent",
      "--checkpoint-block",
      "64",
      "--mutable-suffix",
      "4",
      "--request-channel",
    ]
    .map(OsString::from);
    let widths = &[1, 32, 64, 128];
    let (v, rest) = DialogueOptions::parse(&args, widths).unwrap();
    assert!(v.order == Order::Quarter && v.handoff == Handoff::AdjacentShort);
    assert!(v.trim_rows && v.refresh && v.short_history && v.dispatch == Dispatch::Shared);
    assert_eq!((v.checkpoint_block, v.mutable_suffix), (64, 4));
    assert_eq!(rest, &args[11..]);
    for bank in [&[1, 128][..], &[1, 64, 128], &[1, 32], &[1, 32, 128]] {
      assert!(DialogueOptions::parse(&args[..1], bank).is_err());
    }
    assert!(DialogueOptions::parse(&args, &[1, 32, 64]).is_err());
    for conflict in [
      "--all32",
      "--all64",
      "--fit32",
      "--cost-widths",
      "--residual",
      "--load-used-only",
      "--stages-per-card 2",
      "--delta-transfer split",
      "--delta-transfer overlap",
      "--reset-policies all64",
      "--checkpoint-block 32",
      "--mutable-suffix 4 --adaptive-tails 1",
    ] {
      let mut bad = args[..5].to_vec();
      bad.extend(conflict.split_whitespace().map(OsString::from));
      assert!(DialogueOptions::parse(&bad, widths).is_err(), "{conflict}");
    }
  }

  #[test]
  fn short_history_costs_require_the_measured_configuration() {
    let flags = [
      "--cost-widths",
      "--rows8-window",
      "--shared-dispatch",
      "--refresh-kv",
      "--trim-rows",
      "--short-history",
    ]
    .map(OsString::from);
    for i in 0..flags.len() {
      let mut args = flags.to_vec();
      if i == 1 {
        args[i] = "--rows8".into();
      } else if i != 0 {
        args.remove(i);
      }
      for bank_trim in [false, true] {
        let (mut v, _) = DialogueOptions::parse(&args, &[1, 32, 64, 128]).unwrap();
        if bank_trim && i != 4 {
          assert!(v.merge_trim_rows(true).is_err());
          continue;
        }
        v.merge_trim_rows(bank_trim).unwrap();
        let Order::Cost { short_history, .. } = v.order else {
          panic!("Missing cost policy")
        };
        assert_eq!(short_history, i == 0 || bank_trim);
      }
    }
  }

  #[test]
  fn checkpoint_controls_do_not_change_the_default() {
    let parse = |s: &str| {
      let args: Vec<_> = s.split_whitespace().map(OsString::from).collect();
      DialogueOptions::parse(&args, &[1, 32, 64])
        .map(|(v, _)| (v.checkpoint_block, v.mutable_suffix))
    };
    assert_eq!(parse("--all32").unwrap(), (128, 1));
    assert_eq!(parse("--all64").unwrap(), (128, 1));
    assert_eq!(
      parse("--cost-widths --checkpoint-block 64 --mutable-suffix 4").unwrap(),
      (64, 4)
    );
    assert!(parse("--all64 --checkpoint-block 64 --mutable-suffix 65").is_err());
    assert!(parse("--all64 --mutable-suffix 0").is_err());
    assert!(parse("--all64 --mutable-suffix 4 --mutable-suffix 4").is_err());
    assert!(parse("--all64 --checkpoint-block 64 --adaptive-tails 1").is_err());
  }

  #[test]
  fn shared_delivery_and_recurrence_are_independent_pipeline_controls() {
    let widths = [1, 32, 64, 128];
    for (arg, dispatch) in [
      ("--shared-dispatch", Dispatch::Shared),
      ("--priority-dispatch", Dispatch::Priority),
    ] {
      for (flag, kernel) in [
        ("--rows8", BlockKernel::Rows8),
        ("--rows8-fused", BlockKernel::Rows8Fused),
        ("--rows8-window", BlockKernel::Rows8Window),
      ] {
        let args = [arg, "--all64", flag, "--request-channel"].map(OsString::from);
        let (options, rest) = DialogueOptions::parse(&args, &widths).unwrap();
        assert!(options.dispatch == dispatch && options.kernel == kernel);
        assert_eq!(rest, &args[3..]);
      }
    }
    for flags in [
      "--priority-dispatch",
      "--stripe32 --shared-dispatch",
      "--rows8 --rows8-fused",
      "--rows8 --shared-dispatch --priority-dispatch",
      "--rows8 --priority-dispatch --priority-dispatch",
    ] {
      let args = flags
        .split_whitespace()
        .map(OsString::from)
        .collect::<Vec<_>>();
      assert!(DialogueOptions::parse(&args, &widths).is_err());
    }
  }

  #[test]
  fn paired_stages_validate_the_physical_bank_and_all_scheduling_controls() {
    let args = [
      "--rows8-window",
      "--shared-dispatch",
      "--all64",
      "--stages-per-card",
      "2",
    ]
    .map(OsString::from);
    let widths = &[1, 32, 64, 128];
    let (options, rest) = DialogueOptions::parse(&args, widths).unwrap();
    assert!(options.paired && rest.is_empty());
    assert!(DialogueOptions::parse(&args, &[1, 64, 128]).is_err());
    for (idx, wrong) in [(1, "--trim-rows"), (2, "--cost-widths"), (4, "3")] {
      let mut bad = args.clone();
      bad[idx] = OsString::from(wrong);
      assert!(DialogueOptions::parse(&bad, widths).is_err());
    }
  }

  #[test]
  fn reset_policies_require_a_compatible_shared_bank() {
    let args = [
      "--adaptive-widths",
      "--reset-policies",
      "all64,adaptive,all64",
    ]
    .map(OsString::from);
    let widths = [1, 32, 64, 128];
    let (parsed, left) = DialogueOptions::parse(&args, &widths).unwrap();
    assert!(left.is_empty());
    assert!(parsed.reset_policies == [Order::Half, Order::Adaptive, Order::Half]);
    assert!(DialogueOptions::parse(&args, &[1, 32, 64]).is_err());
    assert!(DialogueOptions::parse(&args[1..], &widths).is_err());
    assert!(DialogueOptions::parse(&args[..2], &widths).is_err());
  }

  #[test]
  fn conversation_needs_a_compiled_width_and_one_handoff() {
    let args = ["--tail64", "--stripe32", "--request-channel"].map(OsString::from);
    assert!(DialogueOptions::parse(&args, &[1, 128]).is_err());
    let (flags, rest) = DialogueOptions::parse(&args, &[1, 64, 128]).unwrap();
    assert!(flags.order == Order::HalfLast && flags.kernel == BlockKernel::Stripe32);
    assert_eq!(rest, &args[2..]);
    let all = ["--rows8", "--all64"].map(OsString::from);
    let route = ["--adaptive-widths", "--adjacent"].map(OsString::from);
    assert!(DialogueOptions::parse(&route, &[1, 32, 64]).is_err());
    let (chosen, _) = DialogueOptions::parse(&route, &[1, 32, 64, 128]).unwrap();
    assert!(chosen.order == Order::Adaptive && chosen.handoff == Handoff::AdjacentShort);
    let small = ["--adaptive-small", "--adjacent"].map(OsString::from);
    for widths in [&[1, 16, 32, 64, 128], &[1, 8, 32, 64, 128]] {
      assert!(DialogueOptions::parse(&small, widths).is_err());
    }
    let (chosen, _) = DialogueOptions::parse(&small, &[1, 8, 16, 32, 64, 128]).unwrap();
    assert!(chosen.order == Order::AdaptiveSmall && chosen.handoff == Handoff::AdjacentShort);
    let (settings, _) = DialogueOptions::parse(&all, &[1, 64, 128]).unwrap();
    assert!(settings.order == Order::Half && settings.kernel == BlockKernel::Rows8);
    assert!(DialogueOptions::parse(&all, &[1, 128]).is_err());
    let limited = ["--load-used-only", "--all64", "--request-channel"].map(OsString::from);
    let (flags, rest) = DialogueOptions::parse(&limited, &[1, 64, 128]).unwrap();
    assert!(flags.load_used_only && rest == &limited[2..]);
    assert!(DialogueOptions::parse(&limited[..1], &[1, 64, 128]).is_err());
    assert!(DialogueOptions::parse(&limited, &[1, 128]).is_err());
    for option in ["--first64", "--tail64", "--residual"] {
      let conflict = ["--all64", option].map(OsString::from);
      assert!(DialogueOptions::parse(&conflict, &[1, 64, 128]).is_err());
    }
    for (order, mode) in [
      ("--all64", Handoff::Adjacent64),
      ("--first64", Handoff::Adjacent),
      ("--tail64", Handoff::Adjacent),
    ] {
      let args = ["--rows8", "--adjacent", order].map(OsString::from);
      let (flags, _) = DialogueOptions::parse(&args, &[1, 64, 128]).unwrap();
      assert!(flags.handoff == mode);
      assert!(DialogueOptions::parse(&args, &[1, 128]).is_err());
    }
    let conflict = ["--rows8", "--stripe32"].map(OsString::from);
    assert!(DialogueOptions::parse(&conflict, &[1, 128]).is_err());
    let (flags, _) = DialogueOptions::parse(&conflict[..1], &[1, 128]).unwrap();
    assert!(flags.kernel == BlockKernel::Rows8);
    let adaptive = ["--adaptive-tails", "6", "--request-channel"].map(OsString::from);
    let (control, rest) = DialogueOptions::parse(&adaptive, &[1, 128]).unwrap();
    assert_eq!(control.crossover, Some(6));
    assert_eq!(rest, &adaptive[2..]);
    for invalid in ["0", "13", "-1", "yes"] {
      let args = ["--adaptive-tails", invalid].map(OsString::from);
      assert!(DialogueOptions::parse(&args, &[1, 128]).is_err());
    }
    let bad = ["--residual", "--adjacent"].map(OsString::from);
    assert!(DialogueOptions::parse(&bad, &[1, 128]).is_err());
  }
}
