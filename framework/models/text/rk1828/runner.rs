//! Select the requested experiment before opening a verified text deployment.
use specferry_rk1828::runtime::{
  generation::{GenerationPolicy, Mode},
  package::{numbers, requests},
  requests::RequestPlan,
  Result,
};
use specferry_rk1828::text::{prefill, resident};
use std::ffi::OsString;
use std::fs;
use std::path::Path;

#[path = "runner/dense.rs"]
mod dense;
#[path = "runner/deployment.rs"]
mod deployment;
#[path = "runner/dialogue.rs"]
mod dialogue;
#[path = "runner/replay.rs"]
mod replay;
#[path = "request_channel.rs"]
mod request_channel;
#[path = "runner/results.rs"]
mod results;
#[path = "runner/rows.rs"]
mod rows;
#[path = "runner/stages.rs"]
mod stages;

use results::report;

fn moe_deployment<'a>(
  bank: &'a OsString,
  base: &'a OsString,
  fixed: &'a OsString,
  layout: &'a OsString,
  depth: usize,
) -> resident::stages::Deployment<'a> {
  resident::stages::Deployment {
    bank: Path::new(bank),
    base: Path::new(base),
    fixed: Path::new(fixed),
    placement: Path::new(layout),
    depth,
  }
}

fn moe_options(args: &[OsString]) -> Result<resident::stages::Options> {
  use resident::stages::{CompactHistory, HistoryWindow, SharedWidth, TailPolicy};
  let mut options = resident::stages::Options::default();
  let mut window = None;
  let mut width = None;
  let mut args = args.iter();
  while let Some(arg) = args.next() {
    let flag = match arg.to_str() {
      Some("--shared-prefill-width") if width.is_none() && options.shared_width.is_none() => {
        options.shared_width = Some(match args.next().and_then(|v| v.to_str()) {
          Some("64") => SharedWidth::Fixed64,
          Some("128") => SharedWidth::Fixed128,
          Some("auto") => SharedWidth::Auto,
          _ => return Err("Expected --shared-prefill-width 64|128|auto".into()),
        });
        continue;
      }
      Some("--tokens-per-pass") if width.is_none() && options.shared_width.is_none() => {
        width = Some(match args.next().and_then(|v| v.to_str()) {
          Some("64") => 64,
          Some("128") => 128,
          _ => return Err("Expected --tokens-per-pass 64|128".into()),
        });
        continue;
      }
      Some("--prefill-window") if window.is_none() => {
        window = Some(match args.next().and_then(|v| v.to_str()) {
          Some("3") => 3,
          Some("4") => 4,
          _ => return Err("Expected --prefill-window 3|4".into()),
        });
        continue;
      }
      Some("--history-window") if options.history_window.is_none() => {
        options.history_window = Some(match args.next().and_then(|v| v.to_str()) {
          Some("long") => HistoryWindow::Long,
          Some("short") => HistoryWindow::Short,
          _ => return Err("Expected --history-window long|short".into()),
        });
        continue;
      }
      Some("--compact-history") if options.compact_history.is_none() => {
        options.compact_history = Some(match args.next().and_then(|v| v.to_str()) {
          Some("wide") => CompactHistory::Wide,
          Some("both") => CompactHistory::Both,
          _ => return Err("Expected --compact-history wide|both".into()),
        });
        continue;
      }
      Some("--tail-policy" | "--compare-tail-policies")
        if options.tail_policy == TailPolicy::Exact && options.compare_tail_policies.is_none() =>
      {
        let value = args
          .next()
          .and_then(|v| v.to_str())
          .ok_or("Missing MoE tail policy")?;
        if arg == "--tail-policy" {
          options.tail_policy = value.parse()?;
        } else {
          options.compare_tail_policies = Some(value.parse()?);
        }
        continue;
      }
      Some("--pipeline-only") => &mut options.pipeline_only,
      Some("--overlap-tail") => &mut options.overlap_tail,
      Some("--overlap-kv") => &mut options.overlap_kv,
      Some("--trim-kv") => &mut options.trim_kv,
      Some("--phase-times") => &mut options.phase_times,
      _ => return Err(format!("Unknown or repeated MoE option {arg:?}").into()),
    };
    if std::mem::replace(flag, true) {
      return Err(format!("Repeated MoE option {arg:?}").into());
    }
  }
  options.prefill_window = window.unwrap_or(options.prefill_window);
  options.tokens_per_pass = width.unwrap_or(options.tokens_per_pass);
  options.validate_width()?;
  if options.compact_history.is_some() && options.history_window.is_none() {
    return Err("--compact-history requires --history-window".into());
  }
  Ok(options)
}

fn moe_audit_options(
  options: &[OsString],
) -> Result<(Option<resident::FixedGraphs<'_>>, Option<&Path>)> {
  let (graphs, options) = match options {
    [flag, kind, dir, rest @ ..] if flag == "--static-m128" => {
      let (attention, ffn) = match kind.to_str() {
        Some("attention") => (true, false),
        Some("ffn") => (false, true),
        Some("both") => (true, true),
        _ => return Err("Use --static-m128 attention|ffn|both DIR".into()),
      };
      let fixed = resident::FixedGraphs {
        root: Path::new(dir),
        attention,
        ffn,
      };
      (Some(fixed), rest)
    }
    _ => (None, options),
  };
  let reference = match options {
    [] => None,
    [fixed, path] if fixed == "--fixed-routes" => Some(Path::new(path)),
    _ => return Err("Expected optional --fixed-routes DIR".into()),
  };

  Ok((graphs, reference))
}

fn routed_generate(root: &Path, base: &Path, ids: &Path, limit: &OsString) -> Result<()> {
  let manifest = fs::read_to_string(base.join("placement.tsv"))?;
  if manifest.lines().next() != Some("specferry-gemma4-14b-a4b-c512-w6a16-v1") {
    return Err("Expected Gemma4 MoE W6 C512".into());
  }
  let layout = fs::read_to_string(base.join("layout"))?;
  let plan = deployment::Manifest::parse(&manifest)?.single(Some(&layout))?;
  let prompt = numbers::<u32>(&fs::read_to_string(ids)?)?;
  let count = limit.to_str().ok_or("Invalid output limit")?.parse()?;
  let result = prefill::generate(root, base, &prompt, count, |heads| {
    deployment::open_graphs(base, &plan, |item| item.name.starts_with("head") == heads)
  })?;
  report(1, &result, result.started_at, true)
}

pub(super) fn generate(args: &[OsString]) -> Result<()> {
  let (args, trace, phase_times) = match args {
    [rest @ .., flag]
      if rest.len() == 7 && rest[0] == "--resident-diagnostic" && flag == "--phase-times" =>
    {
      (rest, None, true)
    }
    [rest @ .., flag, dir]
      if flag == "--trace-stages"
        && ((rest.len() == 7 && rest[0] == "--resident-diagnostic")
          || (rest.len() == 6 && rest[0] == "--routed-prefill")) =>
    {
      (rest, Some(Path::new(dir)), false)
    }
    _ => (args, None, false),
  };

  match args {
    [flag, root, file, layers, action, value, options @ ..] if flag == "--qwen-stages" => {
      let layers = layers
        .to_str()
        .ok_or("Invalid stage layer count")?
        .parse()?;
      let (attention, rest) = rows::attention_options(options);
      stages::run(
        Path::new(root),
        Path::new(file),
        layers,
        action,
        value,
        attention,
        rest,
      )
    }
    [flag, root, first, last, input, count, output, options @ ..]
      if flag == "--qwen-hidden-replay" =>
    {
      let number =
        |n: &OsString| -> Result<usize> { Ok(n.to_str().ok_or("Invalid number")?.parse()?) };
      replay::interval(
        Path::new(root),
        number(first)?,
        number(last)?,
        Path::new(input),
        number(count)?,
        Path::new(output),
        options,
      )
    }
    [flag, root, ids, value, policy, options @ ..]
      if flag == "--qwen-rows" && policy == "--greedy" =>
    {
      let cap = value.to_str().ok_or("Invalid output limit")?.parse()?;
      rows::run(Path::new(root), Path::new(ids), None, cap, options)
    }
    [flag, root, ids, dir, options @ ..] if flag == "--qwen-row-replay" => rows::run(
      Path::new(root),
      Path::new(ids),
      Some(Path::new(dir)),
      0,
      options,
    ),
    [flag, bank, base, fixed, layout, layer, input, plan, output]
      if flag == "--moe-history-probe" =>
    {
      let deployment = moe_deployment(bank, base, fixed, layout, 1);
      resident::history::audit(
        &deployment,
        layer.to_str().ok_or("Invalid layer")?.parse()?,
        Path::new(input),
        Path::new(plan),
        Path::new(output),
      )
    }
    [flag, bank, base, fixed, layout, layer, features, output] if flag == "--moe-window-probe" => {
      let deployment = moe_deployment(bank, base, fixed, layout, 1);
      resident::audit_window(
        &deployment,
        layer.to_str().ok_or("Invalid layer")?.parse()?,
        Path::new(features),
        Path::new(output),
      )
    }
    [flag, bank, base, fixed, layout, input, layers, action, value, options @ ..]
      if flag == "--moe-stages" =>
    {
      let depth = layers.to_str().ok_or("Invalid MoE layer count")?.parse()?;
      let deployment = moe_deployment(bank, base, fixed, layout, depth);
      let (audit, limit) = match action.to_str() {
        Some("--audit") => (Some(Path::new(value)), 0),
        Some("--generate") => (None, value.to_str().ok_or("Invalid limit")?.parse()?),
        _ => return Err("Expected --audit DIR or --generate MAX_NEW".into()),
      };
      let options = moe_options(options)?;
      deployment.compare_with_options(
        &requests(Path::new(input))?,
        audit,
        limit,
        options,
        |result, start| report(1, result, start, true),
      )
    }
    [flag, root, base, ids, layers, output, options @ ..] if flag == "--moe-audit" => {
      let (graphs, reference) = moe_audit_options(options)?;
      resident::audit(
        Path::new(root),
        Path::new(base),
        &numbers::<u32>(&fs::read_to_string(ids)?)?,
        layers.to_str().ok_or("Invalid layer count")?.parse()?,
        Path::new(output),
        reference,
        graphs,
      )
    }
    [flag, root, base, cores, ids, limit, greedy]
      if flag == "--resident-diagnostic" && greedy == "--greedy" =>
    {
      let head_cores = numbers::<u32>(&fs::read_to_string(cores)?)?
        .try_into()
        .map_err(|_| "Expected four head cores")?;
      let prompt = numbers::<u32>(&fs::read_to_string(ids)?)?;
      let count = limit.to_str().ok_or("Invalid output limit")?.parse()?;
      let result = resident::generate(
        Path::new(root),
        Path::new(base),
        &prompt,
        count,
        head_cores,
        trace,
        phase_times,
      )?;
      report(1, &result, result.started_at, true)
    }
    [flag, root, base, prompts, output, greedy]
      if flag == "--routed-prefill" && greedy == "--greedy" =>
    {
      prefill::run(
        Path::new(root),
        Path::new(base),
        requests(Path::new(prompts))?,
        Path::new(output),
        trace,
      )
    }
    [flag, root, base, ids, limit, greedy]
      if flag == "--routed-generate" && greedy == "--greedy" =>
    {
      routed_generate(Path::new(root), Path::new(base), Path::new(ids), limit)
    }
    _ => dense::run(args),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn moe_window_requires_one_optional_pair() {
    let flag = OsString::from("--prefill-window");
    assert_eq!(moe_options(&[]).unwrap().prefill_window, 3);
    for value in [3, 4] {
      let pair = [flag.clone(), value.to_string().into()];
      assert_eq!(moe_options(&pair).unwrap().prefill_window, value);
      assert!(moe_options(&[pair.clone(), pair].concat()).is_err());
    }
    assert!(moe_options(&["--window".into(), "4".into()]).is_err());
    assert!(moe_options(&[flag.clone(), "5".into()]).is_err());
    assert!(moe_options(&[flag]).is_err());
  }

  #[test]
  fn moe_history_window_requires_an_explicit_package_mode() {
    use resident::stages::HistoryWindow;
    assert_eq!(moe_options(&[]).unwrap().history_window, None);
    let flag = "--history-window";
    for (arg, mode) in [
      ("long", HistoryWindow::Long),
      ("short", HistoryWindow::Short),
    ] {
      let pair = [flag, arg].map(OsString::from);
      assert_eq!(moe_options(&pair).unwrap().history_window, Some(mode));
      assert!(moe_options(&[pair.clone(), pair].concat()).is_err());
    }
    assert!(moe_options(&[flag.into(), "auto".into()]).is_err());
    assert!(moe_options(&[flag.into()]).is_err());
  }

  #[test]
  fn moe_compact_history_needs_a_dynamic_package() {
    use resident::stages::CompactHistory;
    let flag = "--compact-history";
    for (arg, mode) in [
      ("wide", CompactHistory::Wide),
      ("both", CompactHistory::Both),
    ] {
      let args = [flag, arg, "--history-window", "short"].map(OsString::from);
      assert_eq!(moe_options(&args).unwrap().compact_history, Some(mode));
      assert!(moe_options(&args[..2]).is_err());
      assert!(moe_options(&[&args[..], &args[..2]].concat()).is_err());
    }
    let bad = ["--history-window", "long", flag, "m1"].map(OsString::from);
    assert!(moe_options(&bad).is_err());
  }

  #[test]
  fn moe_m64_requires_its_own_history_and_unpadded_tail() {
    let parse = |args: &str| {
      moe_options(
        &args
          .split_whitespace()
          .map(OsString::from)
          .collect::<Vec<_>>(),
      )
    };
    let shared = "--shared-prefill-width auto --history-window short --compact-history both";
    assert!(parse(shared).is_err());
    let selected = format!("{shared} --tail-policy m1");
    assert!(parse(&selected).unwrap().shared_width.is_some());
    assert!(parse(&format!("{selected} --tokens-per-pass 128")).is_err());
    assert!(parse(&format!("--tokens-per-pass 64 {selected}")).is_err());
    assert!(parse(&format!("{selected} --shared-prefill-width 64")).is_err());
    assert_eq!(parse("").unwrap().tokens_per_pass, 128);
    assert_eq!(parse("--tokens-per-pass 128").unwrap().tokens_per_pass, 128);
    let valid = "--tokens-per-pass 64 --history-window short --compact-history both";
    assert_eq!(parse(valid).unwrap().tokens_per_pass, 64);
    let tail = "--tail-policy m1 --trim-kv --overlap-kv --overlap-tail";
    assert_eq!(
      parse(&format!("{tail} {valid}")).unwrap().tokens_per_pass,
      64
    );
    for args in [
      "--tokens-per-pass",
      "--tokens-per-pass 64",
      "--tokens-per-pass 64 --history-window short",
      "--tokens-per-pass 64 --history-window long --compact-history both",
      "--tokens-per-pass 64 --history-window short --compact-history wide",
      "--tokens-per-pass 32",
    ] {
      assert!(parse(args).is_err());
    }
    for extra in [
      "--tokens-per-pass 64",
      "--tokens-per-pass 128",
      "--tail-policy m128",
      "--tail-policy auto",
      "--compare-tail-policies m1,m128",
    ] {
      assert!(parse(&format!("{valid} {extra}")).is_err());
    }
  }

  #[test]
  fn moe_controls_are_independent_and_opt_in() {
    let defaults = moe_options(&[]).unwrap();
    assert!(!defaults.pipeline_only && !defaults.overlap_tail && !defaults.trim_kv);
    assert!(!defaults.phase_times && !defaults.overlap_kv);
    let flags = [
      "--pipeline-only",
      "--overlap-tail",
      "--overlap-kv",
      "--trim-kv",
      "--phase-times",
    ];
    for flag in flags {
      assert!(moe_options(&[flag.into()]).is_ok());
      assert!(moe_options(&[flag.into(), flag.into()]).is_err());
    }
    let mut all = flags.map(OsString::from).to_vec();
    all.extend(["--prefill-window", "4"].map(OsString::from));
    let options = moe_options(&all).unwrap();
    assert!(options.pipeline_only && options.overlap_tail);
    assert!(options.trim_kv && options.phase_times && options.overlap_kv);
    assert_eq!(options.prefill_window, 4);
  }

  #[test]
  fn moe_tail_policy_rejects_invalid_or_repeated_values() {
    use resident::stages::TailPolicy;
    assert_eq!(moe_options(&[]).unwrap().tail_policy, TailPolicy::Exact);
    for value in ["m1", "m128", "auto"] {
      let args = ["--tail-policy", value].map(OsString::from);
      assert!(moe_options(&args).is_ok());
      assert!(moe_options(&[args.clone(), args].concat()).is_err());
    }
    assert!(moe_options(&["--tail-policy".into(), "m64".into()]).is_err());
    assert!(moe_options(&["--tail-policy".into()]).is_err());
  }

  #[test]
  fn moe_compare_tail_policies_keeps_order_and_excludes_single_policy() {
    use resident::stages::TailPolicy::{Auto, M1, M128};
    let flag = "--compare-tail-policies";
    for (list, expected) in [
      ("m1,m128,auto", vec![M1, M128, Auto]),
      ("m128,m1,auto", vec![M128, M1, Auto]),
      ("auto", vec![Auto]),
    ] {
      let args = [flag, list, "--pipeline-only"].map(OsString::from);
      let options = moe_options(&args).unwrap();
      assert!(options.pipeline_only);
      assert_eq!(options.compare_tail_policies.unwrap().as_slice(), expected);
    }
    for list in [
      "",
      "m1,",
      ",m1",
      "m1,m1",
      "exact",
      "m128,m64",
      "m1,auto,m128,m1",
    ] {
      assert!(moe_options(&[flag.into(), list.into()]).is_err());
    }
    for args in [
      [flag, "auto", flag, "m1"],
      ["--tail-policy", "auto", flag, "m1"],
      [flag, "m1", "--tail-policy", "auto"],
    ] {
      assert!(moe_options(&args.map(OsString::from)).is_err());
    }
  }
}
