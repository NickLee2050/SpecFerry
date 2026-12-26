//! Single-request runner for a verified, budgeted text deployment.
use specferry_rk1828::qwen4_delta::DeltaTeam;
use specferry_rk1828::runtime::{
  generation::{Generation, GenerationPolicy, Mode},
  package::{numbers, open, requests, FOUR_CARD_ORDER},
  requests::{RequestOptions, RequestPlan},
  Result,
};
use specferry_rk1828::text::gemma::{Gemma, Ports};
use specferry_rk1828::text::profile::TextProfile;
use specferry_rk1828::text::{QwenPipeline, Schedule, TextDecoder, TextModel};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn deployment(text: &str) -> Result<TextProfile> {
  let header = text.lines().next().ok_or("Missing deployment header")?;
  let packed = header.strip_suffix(" packed-m1");
  let profile = TextProfile::parse(packed.unwrap_or(header))?;
  if profile.requires_packed_bank() != packed.is_some() {
    return Err(
      "Only a standalone E4B bank at C512 or larger requires the packed-m1 layout".into(),
    );
  }
  Ok(profile)
}

fn ports(model: TextModel) -> BTreeMap<String, (u32, u32)> {
  let mut expected = BTreeMap::new();
  if model == TextModel::Gemma4 {
    expected.insert("ple".into(), (2, 1));
  }
  for index in 0..model.layer_count() {
    let name = format!("layer-{index:02}");
    if model == TextModel::Gemma4 {
      expected.insert(
        format!("{name}/attention"),
        (7, if index < 24 { 3 } else { 1 }),
      );
    } else if matches!(model, TextModel::Gemma4Moe | TextModel::Gemma4Unified) || index % 4 == 3 {
      expected.insert(format!("{name}/attention"), (6, 3));
    } else {
      expected.insert(format!("{name}/projection"), (1, 1));
      expected.insert(format!("{name}/output"), (2, 1));
    }
  }
  for part in 0..4 {
    expected.insert(format!("head{part}"), (1, 1));
  }
  expected
}

type Placement<'a> = (&'a str, usize, u32, u32, u32);

fn placement(text: &str) -> Result<Vec<Placement<'_>>> {
  let profile = deployment(text)?;
  let mut expected = ports(profile.model);
  if profile.requires_packed_bank() {
    for (name, ports) in &mut expected {
      if name.ends_with("/attention") {
        *ports = (2, 1);
      }
    }
  }
  let mut plan = Vec::new();
  let mut lines = text.lines();
  lines.next();
  for line in lines {
    let mut fields = line.split('\t');
    let name = fields.next().ok_or("Missing graph")?;
    let card: usize = fields.next().ok_or("Missing card")?.parse()?;
    let core: u32 = fields.next().ok_or("Missing core")?.parse()?;
    if fields.next().is_some() || card >= 4 || core >= 8 {
      return Err("Invalid graph placement".into());
    }
    let (inputs, outputs) = expected
      .remove(name)
      .ok_or("Duplicate or unexpected graph")?;
    plan.push((name, card, core, inputs, outputs));
  }
  if !expected.is_empty() {
    return Err("Incomplete graph set".into());
  }
  Ok(plan)
}

fn package_plan<'a>(manifest: &'a str, layout: Option<&str>) -> Result<Vec<Placement<'a>>> {
  let mut plan = placement(manifest)?;
  if let Some(layout) = layout {
    let profile = deployment(manifest)?;
    if layout.trim() != "grouped-c512"
      || profile.capacity != 512
      || !matches!(profile.model, TextModel::Qwen35 | TextModel::Gemma4Moe)
    {
      return Err("Unsupported grouped attention deployment".into());
    }
    for (name, _, _, inputs, outputs) in &mut plan {
      if name.ends_with("/attention") {
        (*inputs, *outputs) = (2, 1);
      }
    }
  }
  Ok(plan)
}

fn report(i: usize, result: &Generation, reset_start: Instant, ranged: bool) -> Result<()> {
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
  println!(
    "ids {}",
    result
      .ids
      .iter()
      .map(u32::to_string)
      .collect::<Vec<_>>()
      .join(" ")
  );
  Ok(())
}

fn validate_stages(plan: &[Placement<'_>]) -> Result<()> {
  for &(name, card, _, _, _) in plan {
    let owner = if let Some(layer) = name.strip_prefix("layer-") {
      layer
        .split_once('/')
        .ok_or("Invalid layer")?
        .0
        .parse::<usize>()?
        / 8
    } else {
      name
        .strip_prefix("head")
        .ok_or("Unexpected pipeline graph")?
        .parse::<usize>()?
    };
    if owner != card {
      return Err(format!("Unexpected pipeline owner of {name}").into());
    }
  }
  Ok(())
}

fn pipeline_requests(
  model: &mut QwenPipeline<'_>,
  ids: &[u32],
  stop: &[u32],
  limit: usize,
  repeats: usize,
  mode: &str,
) -> Result<()> {
  use Schedule::{Full, Pipeline, PipelineDelta, Ranged, Threaded};
  let compare = mode == "--compare-pipeline";
  let mut schedules = match mode {
    "--compare-pipeline" => vec![Full, Ranged, Threaded, Pipeline, PipelineDelta],
    "--pipeline" => vec![Pipeline],
    "--pipeline-delta" => vec![PipelineDelta],
    _ => return Err("Invalid pipeline mode".into()),
  };
  let baseline = if compare {
    let result = model.generate(ids, stop, limit, Full)?;
    model.save_state()?;
    println!("warmup_full_s={:.6}", result.wall.as_secs_f64());
    Some(result.ids)
  } else {
    None
  };
  for i in 1..=repeats {
    for &schedule in &schedules {
      let reset_start = Instant::now();
      let result = model.generate(ids, stop, limit, schedule)?;
      println!("schedule={schedule:?}");
      report(i, &result, reset_start, schedule != Full)?;
      if let Some(expected) = &baseline {
        if expected != &result.ids {
          return Err("Pipeline output differs from the full KV control".into());
        }
        model.check_state()?;
        println!("final_state=exact");
      }
    }
    schedules.reverse();
  }
  Ok(())
}

fn serial_requests(
  model: &mut TextDecoder<'_>,
  ids: &[u32],
  stop: &[u32],
  limit: usize,
  repeats: usize,
  mode: &str,
  team: Option<&DeltaTeam>,
) -> Result<()> {
  let compare = matches!(mode, "--compare-kv" | "--compare-delta");
  let mut baseline = None;
  for i in usize::from(!compare)..=repeats {
    // Each comparison toggles one factor. Keep KV ranged in the DeltaNet control.
    let ranged = mode != "full" && (i != 0 || team.is_some());
    let workers = if i == 0 { None } else { team };
    let reset_start = Instant::now();
    let result = model.generate_with_team(ids, stop, limit, ranged, workers)?;
    println!("delta_threads={}", workers.map_or(1, DeltaTeam::threads));
    report(i, &result, reset_start, ranged)?;
    if i == 0 {
      baseline = Some(result.ids);
    } else if baseline.as_ref().is_some_and(|ids| ids != &result.ids) {
      return Err("Greedy output differs from the comparison control".into());
    }
  }
  Ok(())
}

fn run_prompts(
  prompts: &[Vec<u32>],
  multiple: bool,
  limits: &RequestPlan,
  maximum: usize,
  mut run: impl FnMut(&[u32], usize) -> Result<()>,
) -> Result<()> {
  for (trial, ids, limit) in limits.scheduled(prompts, maximum) {
    if multiple {
      println!("trial={trial} n={}", ids.len());
    }
    run(ids, limit)?;
  }
  Ok(())
}

pub(super) fn generate(args: &[OsString]) -> Result<()> {
  let (args, trace) = match args {
    [rest @ .., flag, dir]
      if flag == "--trace-stages" && rest.len() == 7 && rest[0] == "--resident-diagnostic" =>
    {
      (rest, Some(Path::new(dir)))
    }
    _ => (args, None),
  };
  if let [flag, root, base, cores, ids, limit, greedy] = args {
    if flag == "--resident-diagnostic" && greedy == "--greedy" {
      let head_cores = numbers::<u32>(&fs::read_to_string(cores)?)?
        .try_into()
        .map_err(|_| "Expected four head cores")?;
      let prompt = numbers::<u32>(&fs::read_to_string(ids)?)?;
      let count = limit.to_str().ok_or("Invalid output limit")?.parse()?;
      let result = specferry_rk1828::text::resident::generate(
        Path::new(root),
        Path::new(base),
        &prompt,
        count,
        head_cores,
        trace,
      )?;
      return report(1, &result, result.started_at, true);
    }
  }
  if let [flag, root, base, prompts, output, greedy] = args {
    if flag == "--routed-prefill" && greedy == "--greedy" {
      return specferry_rk1828::text::prefill::run(
        Path::new(root),
        Path::new(base),
        requests(Path::new(prompts))?,
        Path::new(output),
      );
    }
  }
  if let [flag, root, base, ids, limit, greedy] = args {
    if flag == "--routed-generate" && greedy == "--greedy" {
      let base = Path::new(base);
      let manifest = fs::read_to_string(base.join("placement.tsv"))?;
      if manifest.lines().next() != Some("specferry-gemma4-14b-a4b-c512-w6a16-v1") {
        return Err("Expected Gemma4 MoE W6 C512".into());
      }
      let layout = fs::read_to_string(base.join("layout"))?;
      let plan = package_plan(&manifest, Some(&layout))?;
      let prompt = numbers::<u32>(&fs::read_to_string(ids)?)?;
      let count = limit.to_str().ok_or("Invalid output limit")?.parse()?;
      let result = specferry_rk1828::text::prefill::generate(
        Path::new(root),
        base,
        &prompt,
        count,
        |heads| {
          let mut graphs = BTreeMap::new();
          for &(name, card, core, inputs, outputs) in &plan {
            if name.starts_with("head") == heads {
              graphs.insert(
                name.to_owned(),
                open(base, name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
              );
            }
          }
          Ok(graphs)
        },
      )?;
      return report(1, &result, result.started_at, true);
    }
  }
  let (args, options) = RequestOptions::split(args)?;
  let multiple = args.last().is_some_and(|arg| arg == "--requests");
  let args = &args[..args.len() - usize::from(multiple)];
  if !(5..=6).contains(&args.len()) || args[4] != "--greedy" {
    return Err("Expected package, IDs, limit, repeats and --greedy".into());
  }
  let mode = match args.get(5) {
    None => "full",
    Some(value) => value.to_str().ok_or("Invalid mode")?,
  };
  let compare = matches!(mode, "--compare-kv" | "--compare-delta");
  let pipeline = matches!(
    mode,
    "--pipeline" | "--pipeline-delta" | "--compare-pipeline"
  );
  let parallel = matches!(
    mode,
    "--compare-delta" | "--parallel-delta" | "--pipeline-delta" | "--compare-pipeline"
  );
  if !(compare || pipeline || parallel || matches!(mode, "full" | "--ranged-kv")) {
    return Err("Unknown generation mode".into());
  }
  let root = Path::new(&args[0]);
  let prompts = if multiple {
    requests(Path::new(&args[1]))?
  } else {
    vec![numbers::<u32>(&fs::read_to_string(&args[1])?)?]
  };
  let limit = args[2].to_str().ok_or("Invalid limit")?.parse()?;
  let repeats: usize = args[3].to_str().ok_or("Invalid repeat count")?.parse()?;
  let manifest = fs::read_to_string(root.join("placement.tsv"))?;
  let profile = deployment(&manifest)?;
  let model_type = profile.model;
  let capacity = profile.capacity;
  let precision = profile.precision.label();
  if profile.requires_packed_bank() && mode != "--ranged-kv" {
    return Err("Packed M1 uses --ranged-kv".into());
  }
  if (parallel || pipeline) && !profile.supports_pipeline() {
    return Err("Parallel execution requires the Qwen3.5-9B package".into());
  }
  let (vocabulary, stop) = profile.vocabulary();
  let policy = GenerationPolicy::new(vocabulary, stop, capacity)?;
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
  let plan = package_plan(&manifest, layout.as_deref())?;
  let start = Instant::now();
  let report_setup = || {
    println!(
      "precision={precision} capacity={capacity} {input} prepare_s={:.6}",
      start.elapsed().as_secs_f64()
    );
  };
  let team = DeltaTeam::for_decode(if parallel { 4 } else { 1 })?;
  if pipeline {
    validate_stages(&plan)?;
    let mut heads = BTreeMap::new();
    for &(name, card, core, inputs, outputs) in &plan {
      if name.starts_with("head") {
        heads.insert(
          name,
          open(root, name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
        );
      }
    }
    let result = QwenPipeline::with_stages(
      root,
      capacity,
      [
        &heads["head0"],
        &heads["head1"],
        &heads["head2"],
        &heads["head3"],
      ],
      |stage| {
        let mut graphs = BTreeMap::new();
        for &(name, card, core, inputs, outputs) in &plan {
          if card == stage && name.starts_with("layer-") {
            graphs.insert(
              name.to_owned(),
              open(root, name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
            );
          }
        }
        Ok(graphs)
      },
      team.as_ref(),
      |model| {
        report_setup();
        println!(
          "pipeline_stages=4 available_delta_threads={}",
          team.as_ref().map_or(1, DeltaTeam::threads)
        );
        run_prompts(&prompts, multiple, &limits, limit, |ids, limit| {
          pipeline_requests(model, ids, stop, limit, repeats, mode)
        })
      },
    );
    for graph in heads.into_values() {
      graph.close()?;
    }
    return result;
  }
  let mut graphs = BTreeMap::new();
  for (name, card, core, inputs, outputs) in plan {
    graphs.insert(
      name,
      open(root, name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
    );
  }
  if profile.requires_packed_bank() {
    let mut model = Gemma::new(
      root,
      capacity,
      Ports::Packed,
      |name| {
        graphs
          .get(name)
          .ok_or_else(|| format!("Missing graph {name}").into())
      },
      None,
    )?;
    report_setup();
    let result = run_prompts(&prompts, multiple, &limits, limit, |ids, limit| {
      let mut baseline = None;
      for i in 1..=repeats {
        let start = Instant::now();
        let (generated, _) = model.generate(ids, Mode::Generate(limit), false, None)?;
        report(i, &generated, start, true)?;
        if baseline
          .as_ref()
          .is_some_and(|previous| previous != &generated.ids)
        {
          return Err("Packed M1 results changed after reset".into());
        }
        baseline = Some(generated.ids);
      }
      Ok(())
    });
    drop(model);
    for graph in graphs.into_values() {
      graph.close()?;
    }
    return result;
  }
  let mut model = TextDecoder::from_graphs(root, model_type, capacity, |name| {
    graphs
      .get(name)
      .ok_or_else(|| format!("Missing graph {name}").into())
  })?;
  report_setup();
  let result = run_prompts(&prompts, multiple, &limits, limit, |ids, limit| {
    serial_requests(&mut model, ids, stop, limit, repeats, mode, team.as_ref())
  });
  drop(model);
  for graph in graphs.into_values() {
    graph.close()?;
  }
  result
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn grouped_layout_changes_only_supported_attention_ports() {
    for name in ["qwen35-9b", "gemma4-14b-a4b"] {
      let mut text = format!("specferry-{name}-c512-w4a16-v1\n");
      let expected = ports(deployment(&text).unwrap().model);
      for key in expected.keys() {
        text.push_str(&format!("{key}\t0\t1\n"));
      }
      assert_eq!(
        package_plan(&text, None).unwrap(),
        placement(&text).unwrap()
      );
      for (key, _, _, inputs, outputs) in package_plan(&text, Some("grouped-c512\n")).unwrap() {
        let counts = if key.ends_with("/attention") {
          (2, 1)
        } else {
          expected[key]
        };
        assert_eq!((inputs, outputs), counts);
      }
      assert!(package_plan(&text, Some("unknown")).is_err());
      assert!(package_plan(&text.replace("c512", "c1024"), Some("grouped-c512")).is_err());
    }
  }

  #[test]
  fn pipeline_checks_layer_and_head_ownership() {
    let mut plan = [
      ("layer-07/attention", 0, 0, 6, 3),
      ("layer-08/output", 1, 0, 2, 1),
      ("head3", 3, 0, 1, 1),
    ];
    assert!(validate_stages(&plan).is_ok());
    plan[1].1 = 0;
    assert!(validate_stages(&plan).is_err());
  }

  #[test]
  fn qwen35_dense_plan() {
    let graphs = ports(TextModel::Qwen35);
    assert_eq!(graphs.len(), 60);
    assert_eq!(graphs["layer-30/projection"], (1, 1));
    assert_eq!(graphs["layer-30/output"], (2, 1));
    assert_eq!(graphs["layer-31/attention"], (6, 3));
    for capacity in [128, 512, 1024, 2048] {
      let mut plan = format!("specferry-qwen35-9b-c{capacity}-w4a16-v1\n");
      for name in graphs.keys() {
        plan.push_str(&format!("{name}\t1\t2\n"));
      }
      assert_eq!(placement(&plan).unwrap().len(), 60);
      let compiled = deployment(&plan).unwrap().capacity;
      assert_eq!(compiled, capacity);
      let policy = GenerationPolicy::new(248320, &[248046, 248044], compiled).unwrap();
      let ids = vec![1; 496];
      assert_eq!(
        policy.validate(&ids, Mode::Generate(16)).is_ok(),
        capacity >= 512
      );
    }
    assert!(deployment("specferry-qwen35-9b-c4096-w4a16-v1").is_err());
    assert!(deployment("specferry-unknown-c128-w4a16-v1").is_err());
  }

  #[test]
  fn packed_m1_requires_the_explicit_e4b_layout() {
    let mut text = String::from("specferry-gemma4-e4b-c512-w6a16-v1 packed-m1\n");
    for name in ports(TextModel::Gemma4).keys() {
      text.push_str(&format!("{name}\t0\t1\n"));
    }
    for (name, _, _, inputs, outputs) in placement(&text).unwrap() {
      if name.ends_with("/attention") {
        assert_eq!((inputs, outputs), (2, 1));
      }
    }
    assert!(deployment(&text.replace(" packed-m1", "")).is_err());
    assert!(deployment(&text.replace("e4b", "12b")).is_err());
  }

  #[test]
  fn gemma_precision_is_part_of_the_deployment() {
    for precision in ["w4a16", "w6a16", "w8a16"] {
      let header = format!("specferry-gemma4-14b-a4b-c512-{precision}-v1");
      let profile = deployment(&header).unwrap();
      assert!(matches!(profile.model, TextModel::Gemma4Moe));
      assert_eq!(profile.capacity, 512);
      assert_eq!(profile.precision.label(), precision.to_uppercase());
    }
    assert!(deployment("specferry-gemma4-12b-c128-w8a16-v1").is_err());
  }

  #[test]
  fn gemma_graph_sets() {
    let e4b = ports(TextModel::Gemma4);
    assert_eq!(e4b.len(), 47);
    assert_eq!(e4b["layer-24/attention"], (7, 1));
    let dense = ports(
      deployment("specferry-gemma4-12b-c512-w4a16-v1")
        .unwrap()
        .model,
    );
    assert_eq!(dense.len(), 52);
    assert_eq!(dense["layer-47/attention"], (6, 3));
    let moe = ports(
      deployment("specferry-gemma4-14b-a4b-c512-w4a16-v1")
        .unwrap()
        .model,
    );
    assert_eq!(moe.len(), 34);
    assert_eq!(moe["layer-24/attention"], (6, 3));
  }

  #[test]
  fn require_exact_plan_before_device_open() {
    let mut text = String::from("specferry-qwen35-9b-c128-w4a16-v1\n");
    assert!(placement(&text).is_err());
    for name in ports(TextModel::Qwen35).keys() {
      text.push_str(&format!("{name}\t0\t1\n"));
    }
    assert_eq!(placement(&text).unwrap().len(), 60);
    assert!(placement(&text.replacen("\t1\n", "\t8\n", 1)).is_err());
    text.push_str("head0\t0\t1\n");
    assert!(placement(&text).is_err());
  }
}
