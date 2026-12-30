//! Paired dense Gemma4 generation on a verified four-card placement.
//! The caller checks deployment integrity and combined per-core budgets before launch.
use specferry_rk1828::graph::Graph;
use specferry_rk1828::runtime::{
  generation::Mode,
  package::{numbers, open, requests, FOUR_CARD_ORDER},
  requests::RequestOptions,
  Result,
};
use specferry_rk1828::text::gemma::{Bank, Gemma, Ports, Snapshot};
use specferry_rk1828::text::profile::{Precision, TextProfile};
use specferry_rk1828::text::rows::{e4b_rows, repeat_layout, E4bHistory};
use specferry_rk1828::text::TextModel;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

mod placement;
mod unified;
use placement::{HEAD_CORES, PLE_CORES};
pub(super) const USAGE: &str = concat!(
  "specferry_rk1828_gemma_generate BASE PACKED_M1_OR_DASH WIDE_OR_DASH ",
  "PROMPT_IDS CHECK_IDS FORCED_ID LIMIT REPEATS OUTPUT --greedy ",
  "[--shared-readers SEPARATE_WIDE] [--requests IDS] [--paired-placement TSV] ",
  "[--m1-tail N | --m1-tail-only N] [--kv-sync active|compare] [--wide-capacity 512] ",
  "[--history-policy fixed|refresh|reuse|compare|joint|joint-compare|isolate|split-compare]\n",
  "specferry_rk1828_gemma_generate --unified PACKAGE IDS LIMIT REPEATS --greedy [--audit \
    FORCED_ID OUTPUT] [--measured-host-mib PEAK] [--requests IDS] [--m1-tail N]\n",
  "Append --request-caps N,N,... for independent prompts within the global limit.\n",
  "Append --skip-duplicates to skip identical ID and cap pairs within this batch only."
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum KvSync {
  Active,
  Compare,
}

#[derive(Default)]
struct Options<'a> {
  readers: Option<&'a Path>,
  prompts: Option<&'a Path>,
  tail: Option<usize>,
  tail_only: bool,
  placement: Option<&'a Path>,
  sync: Option<KvSync>,
  policy: Option<&'a str>,
  short: bool,
}

impl<'a> Options<'a> {
  fn parse(args: &'a [OsString]) -> Result<Self> {
    let mut options = Self::default();
    for pair in args.chunks(2) {
      let [name, value] = pair else {
        return Err(USAGE.into());
      };
      match name.to_str() {
        Some("--shared-readers") if options.readers.is_none() => {
          options.readers = Some(Path::new(value));
        }
        Some("--requests") if options.prompts.is_none() => {
          options.prompts = Some(Path::new(value));
        }
        Some("--paired-placement") if options.placement.is_none() => {
          options.placement = Some(Path::new(value));
        }
        Some("--kv-sync") if options.sync.is_none() => {
          options.sync = Some(match value.to_str() {
            Some("active") => KvSync::Active,
            Some("compare") => KvSync::Compare,
            _ => return Err(USAGE.into()),
          });
        }
        Some("--wide-capacity") if !options.short && value == "512" => options.short = true,
        Some("--history-policy") if options.policy.is_none() => {
          options.policy = Some(match value.to_str() {
            Some(
              s @ ("fixed" | "refresh" | "reuse" | "compare" | "joint" | "joint-compare"
              | "isolate" | "split-compare"),
            ) => s,
            _ => return Err(USAGE.into()),
          });
        }
        Some("--m1-tail" | "--m1-tail-only") if options.tail.is_none() => {
          options.tail_only = name == "--m1-tail-only";
          options.tail = Some(value.to_str().ok_or("Expected a tail length")?.parse()?);
        }
        _ => return Err(USAGE.into()),
      }
    }
    if options.sync == Some(KvSync::Compare) && options.tail_only {
      return Err("Use --m1-tail for a comparison with padded wide Prefill".into());
    }
    if options.policy.is_some()
      && (options.short
        || options.sync != Some(KvSync::Active)
        || (options.tail.is_some() && !options.tail_only))
    {
      return Err("Variable history needs --kv-sync active and a common tail policy".into());
    }
    Ok(options)
  }

  fn schedule(&self, model: &mut Gemma<'_>, name: &str, tail: usize) -> Result<()> {
    if self.policy.is_some() {
      model.set_history_policy(match name {
        "fixed" => E4bHistory::Fixed,
        "refresh" => E4bHistory::Refresh,
        "reuse" => E4bHistory::Reuse,
        "width" => E4bHistory::WidthOnly,
        "full" => E4bHistory::JointFull,
        "clean" => E4bHistory::JointClean,
        "split" => E4bHistory::JointSplit,
        "joint" => E4bHistory::Joint,
        _ => return Err("Unknown history policy".into()),
      })?;
    } else if self.sync.is_some() || self.short {
      let active = self.sync == Some(KvSync::Active)
        || (self.sync == Some(KvSync::Compare) && matches!(name, "active" | "tail"));
      model.set_paired_history(if self.short { 512 } else { 2048 }, active)?;
    }
    model.set_m1_tail(tail)
  }
}

fn parse_bank(description: &str, profile: TextProfile) -> Result<(usize, Ports)> {
  let fields: Vec<_> = description.split_whitespace().collect();
  let [model, width, layout] = fields.as_slice() else {
    return Err("Malformed Gemma bank description".into());
  };
  let rows = width.parse()?;
  let expected = format!(
    "gemma4-e4b-c{}-{}-v1",
    profile.capacity,
    profile.precision.label().to_ascii_lowercase()
  );
  if *model != expected || !e4b_rows(profile.capacity, rows) {
    return Err("Incompatible Gemma bank model, capacity or row count".into());
  }
  let ports = match *layout {
    "packed" => Ports::Packed,
    "separate" => Ports::Separate,
    "producers" if rows > 1 => Ports::ProducersOnly,
    _ => return Err("Unknown Gemma bank port layout".into()),
  };
  Ok((rows, ports))
}

fn verify_bank(root: &Path, profile: TextProfile) -> Result<(usize, Ports)> {
  parse_bank(&fs::read_to_string(root.join("bank.txt"))?, profile)
}

fn wide_layout(
  bank: (usize, Ports),
  narrow: Ports,
  readers: Option<(usize, Ports)>,
  capacity: usize,
) -> Result<Ports> {
  let (rows, ports) = bank;
  let layout = match (narrow, ports, readers) {
    // The archived C512 pilot labels the wide bank packed. Its explicit
    // reader overlay points to the separate-port layers 24 through 41.
    (Ports::Packed, Ports::Packed, Some((n, Ports::Separate))) if n == rows => Ports::ProducersOnly,
    (Ports::Packed, Ports::ProducersOnly, None) => Ports::ProducersOnly,
    (a, b, None) if a == b => a,
    _ => return Err("Incompatible Gemma shared-reader bank".into()),
  };
  if rows == 1 || (capacity >= 512 && layout != Ports::ProducersOnly) {
    return Err("Expected a wide bank with separate reader ports at C512 and above".into());
  }
  Ok(layout)
}

type Graphs = BTreeMap<String, Graph>;

fn layer_core(index: usize, wide: bool, profile: TextProfile) -> u32 {
  placement::core(
    index,
    wide,
    profile.capacity,
    profile.precision == Precision::W8A16,
  )
}

type Locations = BTreeMap<String, (usize, u32)>;

// The CLI budgets the two banks together. Reject partial maps before opening any graph.
fn paired_locations(text: &str, header: &str) -> Result<Locations> {
  let mut lines = text.lines();
  if lines.next() != Some(header) {
    return Err("Placement does not match the packed M1 package".into());
  }
  let mut locations = Locations::new();
  for line in lines {
    let mut fields = line.split('\t');
    let name = fields.next().ok_or("Missing graph")?;
    let card = fields.next().ok_or("Missing card")?.parse::<usize>()?;
    let core = fields.next().ok_or("Missing core")?.parse::<u32>()?;
    if card >= FOUR_CARD_ORDER.len()
      || core >= 8
      || fields.next().is_some()
      || locations.insert(name.into(), (card, core)).is_some()
    {
      return Err(format!("Invalid paired placement for {name}").into());
    }
  }
  for i in 0..42 {
    for prefix in ["", "wide/"] {
      let name = format!("{prefix}layer-{i:02}/attention");
      if !locations.contains_key(&name) {
        return Err(format!("Missing placement for {name}").into());
      }
    }
  }
  if locations.len() != 84 {
    return Err("Unexpected graph outside the two E4B layer banks".into());
  }
  Ok(locations)
}

fn open_layers(
  root: &Path,
  ports: Ports,
  wide: bool,
  readers: Option<&Path>,
  profile: TextProfile,
  locations: Option<&Locations>,
) -> Result<Graphs> {
  let mut graphs = Graphs::new();
  let dynamic = wide && root.join("history.tsv").try_exists()?;
  let joint = dynamic && root.join("query-rows.tsv").try_exists()?;
  for i in 0..42 {
    let name = format!("layer-{i:02}/attention");
    let (card, core) = if let Some(map) = locations {
      let key = if wide {
        format!("wide/{name}")
      } else {
        name.clone()
      };
      *map.get(&key).ok_or("Layer placement missing")?
    } else {
      (i * 4 / 42, layer_core(i, wide, profile))
    };
    let packed = ports.packed(i);
    let source = if packed {
      root
    } else {
      readers.unwrap_or(root)
    };
    let (inputs, outputs) = if packed {
      (2, 1)
    } else {
      (7, if i < 24 { 3 } else { 1 })
    };
    let graph = if dynamic {
      Graph::open_multi(
        FOUR_CARD_ORDER[card].as_ref(),
        &source.join(&name),
        inputs,
        outputs,
        core,
        if joint {
          E4bHistory::JOINT_SHAPES
        } else {
          E4bHistory::CAPACITIES.len()
        },
      )?
    } else {
      open(source, &name, FOUR_CARD_ORDER[card], inputs, outputs, core)?
    };
    graphs.insert(name, graph);
  }
  Ok(graphs)
}

fn get<'a>(graphs: &'a Graphs, key: &str) -> Result<&'a Graph> {
  graphs
    .get(key)
    .ok_or_else(|| format!("Missing Gemma graph {key}").into())
}

fn benchmark(
  model: &mut Gemma<'_>,
  prompt: &[u32],
  wide: bool,
  limit: usize,
  repeat: usize,
) -> Result<Vec<u32>> {
  let reset = Instant::now();
  let (gen, first) = model.generate(prompt, Mode::Generate(limit), wide, None)?;
  let reset_s = gen.started_at.duration_since(reset).as_secs_f64();
  let first_s = first.unwrap_or_default().as_secs_f64();
  let usage = model.usage();
  if usage.capacity_blocks != [0; 3] {
    let [short, medium, long] = usage.capacity_blocks;
    println!("c512_blocks={short} c1024_blocks={medium} c2048_blocks={long}");
    let [small, medium, large] = usage.query_blocks;
    println!("m32_blocks={small} m64_blocks={medium} m128_blocks={large}");
  }
  if usage.history_bytes != 0 {
    println!("history_bytes={}", usage.history_bytes);
  }
  println!(
    "wide_blocks={} wide_rows={} single_rows={} decode_rows={} incremental_calls={}",
    usage.wide_blocks,
    usage.wide_rows,
    usage.single_rows,
    usage.decode_rows,
    usage.incremental_calls
  );
  println!(
    "wide={wide} repeat={repeat} input_tokens={} output_tokens={} reset_s={reset_s:.6} \
      ttft_s={:.6} wall_s={:.6} first_decode_s={first_s:.6} output_tok_s={:.6} \
      post_first_tok_s={:.6} stop_reason={}",
    prompt.len(),
    gen.ids.len(),
    gen.ttft.as_secs_f64(),
    gen.wall.as_secs_f64(),
    gen.output_rate().ok_or("No generation time")?,
    gen.post_first_rate().unwrap_or(0.),
    gen.stop_reason.label()
  );
  println!(
    "ids {}",
    gen
      .ids
      .iter()
      .map(u32::to_string)
      .collect::<Vec<_>>()
      .join(" ")
  );
  Ok(gen.ids)
}

pub(super) fn run(args: &[OsString]) -> Result<()> {
  if args.first().is_some_and(|arg| arg == "--unified") {
    return unified::run(args);
  }
  let (args, requests_options) = RequestOptions::split(args)?;
  if args.len() < 10 || args[9] != "--greedy" {
    return Err(USAGE.into());
  }
  let options = Options::parse(&args[10..])?;
  let root = Path::new(&args[0]);
  let manifest = fs::read_to_string(root.join("placement.tsv"))?;
  let header = manifest.lines().next().ok_or("Missing E4B header")?;
  let integrated = header.strip_suffix(" packed-m1");
  let profile = TextProfile::parse(integrated.unwrap_or(header))?;
  if profile.model != TextModel::Gemma4 {
    return Err("Expected a Gemma4-E4B base".into());
  }
  let capacity = profile.capacity;
  let external = args[1] != "-";
  if integrated.is_some() && (external || !profile.requires_packed_bank()) {
    return Err("Integrated M1 requires at least a C512 base without an external M1 bank".into());
  }
  let packed = integrated.is_some() || external;
  let ports = if packed {
    Ports::Packed
  } else {
    Ports::Separate
  };
  let readers = options.readers;
  let single = if external { Path::new(&args[1]) } else { root };
  let wide_root = (args[2] != "-").then(|| Path::new(&args[2]));
  let repeat = repeat_layout(root)?;
  if (repeat && integrated.is_none())
    || (external && repeat_layout(single)?)
    || wide_root
      .map(repeat_layout)
      .transpose()?
      .is_some_and(|v| v != repeat)
  {
    return Err("Mismatched Gemma attention banks".into());
  }
  let prompt = numbers::<u32>(&fs::read_to_string(&args[3])?)?;
  let check = numbers::<u32>(&fs::read_to_string(&args[4])?)?;
  let integer =
    |i: usize| -> Result<usize> { Ok(args[i].to_str().ok_or("Expected integer")?.parse()?) };
  let forced = [u32::try_from(integer(5)?)?];
  let limit = integer(6)?;
  let repeats = integer(7)?;
  let out = Path::new(&args[8]);
  let policy = profile.model.generation_policy(capacity)?;
  policy.validate(&prompt, Mode::Forced(&forced))?;
  policy.validate(&check, Mode::Generate(8))?;
  if !matches!(repeats, 1..=4)
    || (profile.requires_packed_bank() && !packed)
    || (external && verify_bank(single, profile)? != (1, Ports::Packed))
  {
    return Err("Invalid Gemma comparison inputs".into());
  }
  let (rows, wide_ports) = match wide_root {
    Some(dir) => {
      let mut physical = profile;
      if options.short {
        physical.capacity = 512;
      }
      let wide = verify_bank(dir, physical)?;
      if !profile.supports_wide(wide.0) {
        return Err("Unsupported E4B wide bank".into());
      }
      let overlay = readers.map(|r| verify_bank(r, profile)).transpose()?;
      (wide.0, wide_layout(wide, ports, overlay, capacity)?)
    }
    None if readers.is_none() => (1, ports),
    None => return Err("Shared readers require a wide bank".into()),
  };
  let inputs = match options.prompts {
    Some(path) => requests(path)?,
    None => vec![prompt.clone()],
  };
  let limits = requests_options.plan(&inputs, options.prompts.is_some(), limit)?;
  limits.validate_generation(&inputs, limit, policy)?;
  let capacities = wide_root.map(|dir| dir.join("history.tsv"));
  let joint = if let Some(dir) = wide_root {
    let file = dir.join("query-rows.tsv");
    if file.try_exists()? {
      if fs::read_to_string(file)? != "32 64 128\n" {
        return Err("Invalid E4B query widths".into());
      }
      true
    } else {
      false
    }
  } else {
    false
  };
  if (joint && options.policy.is_none())
    || (!joint
      && matches!(
        options.policy,
        Some("joint" | "joint-compare" | "isolate" | "split-compare")
      ))
  {
    return Err("Joint scheduling requires the matching E4B query bank".into());
  }
  let dynamic = capacities
    .as_ref()
    .map(|p| p.try_exists())
    .transpose()?
    .unwrap_or(false);
  if dynamic != options.policy.is_some()
    || (dynamic
      && (profile.precision != Precision::W4A16
        || readers.is_some()
        || fs::read_to_string(capacities.unwrap())? != "512 1024 2048\n"))
  {
    return Err("E4B history policy and M128 bank do not match".into());
  }
  if options.tail.is_some_and(|n| n == 0 || n >= rows)
    || inputs
      .iter()
      .chain([&prompt, &check])
      .any(|x| x.len().div_ceil(rows) * rows > capacity)
  {
    return Err("Invalid tail length or padded Gemma capacity".into());
  }
  let locations = match options.placement {
    Some(file) if integrated.is_some() && rows == 128 && readers.is_none() => {
      Some(paired_locations(&fs::read_to_string(file)?, header)?)
    }
    Some(_) => return Err("Paired placement requires integrated M1 and M128 banks".into()),
    None => None,
  };
  if (options.sync.is_some() || options.short)
    && (capacity != 2048 || !repeat || locations.is_none() || wide_ports != Ports::ProducersOnly)
  {
    return Err("E4B KV options require the paired C2048 repeat-current deployment".into());
  }
  if options.short
    && inputs
      .iter()
      .chain([&prompt, &check])
      .any(|x| x.len() > 384)
  {
    return Err("E4B C512 Prefill accepts at most 384 prompt rows".into());
  }
  fs::create_dir(out)?;
  let start = Instant::now();
  let mut narrow = open_layers(single, ports, false, None, profile, locations.as_ref())?;
  narrow.insert(
    "ple".into(),
    open(root, "ple", FOUR_CARD_ORDER[0], 2, 1, PLE_CORES[0])?,
  );
  for (i, card) in FOUR_CARD_ORDER.iter().enumerate() {
    let name = format!("head{i}");
    narrow.insert(name.clone(), open(root, &name, card, 1, 1, HEAD_CORES[i])?);
  }
  let mut wide = Graphs::new();
  let bank = if let Some(dir) = wide_root {
    wide = open_layers(dir, wide_ports, true, readers, profile, locations.as_ref())?;
    wide.insert(
      "ple".into(),
      open(dir, "ple", FOUR_CARD_ORDER[0], 2, 1, PLE_CORES[1])?,
    );
    Some(Bank::bind(rows, wide_ports, |name| get(&wide, name))?)
  } else {
    None
  };
  let mut model = Gemma::new(root, capacity, ports, |name| get(&narrow, name), bank)?;
  println!(
    "precision={} capacity={capacity} packed={packed} rows={rows} repeat_kv={repeat} \
      wide_ports={wide_ports:?} prepare_s={:.6}",
    profile.precision.label(),
    start.elapsed().as_secs_f64()
  );
  // Compare short tails directly with padded wide Prefill, without
  // charging a full single-row Prefill for every long prompt.
  let mut modes = match options.tail {
    Some(n) if options.tail_only => vec![("tail", true, n)],
    Some(n) => vec![("wide", true, 0), ("tail", true, n)],
    None if wide_root.is_some() => vec![("single", false, 0), ("wide", true, 0)],
    None => vec![("single", false, 0)],
  };
  let compare = options.sync == Some(KvSync::Compare);
  let isolate = options.policy == Some("isolate");
  let split = options.policy == Some("split-compare");
  let compare_joint = options.policy == Some("joint-compare") || isolate || split;
  let compare_history = options.policy == Some("compare") || compare_joint;
  let baseline_name = if split {
    "joint"
  } else if compare_joint {
    "reuse"
  } else {
    "fixed"
  };
  if let Some(name) = options.policy {
    let tail = options.tail.unwrap_or(0);
    modes = if isolate {
      ["reuse", "width", "joint", "full", "clean"]
        .map(|n| (n, true, tail))
        .to_vec()
    } else if split {
      if tail != 1 {
        return Err("Split comparison requires --m1-tail-only 1".into());
      }
      vec![("joint", true, tail), ("split", true, tail)]
    } else if compare_joint {
      vec![("reuse", true, tail), ("joint", true, tail)]
    } else if compare_history {
      vec![
        ("fixed", true, tail),
        ("refresh", true, tail),
        ("reuse", true, tail),
      ]
    } else {
      vec![(name, true, tail)]
    };
  }
  if compare {
    let index = modes.iter().position(|m| m.0 == "wide").ok_or(USAGE)?;
    modes.insert(index + 1, ("active", true, 0));
  }
  let mut baseline = None;
  // Numerical comparisons have their own verdict. Close every graph before
  // reporting it so the supervisor can check release even on a mismatch.
  let mut mismatch = None;
  for &(name, is_wide, tail) in &modes {
    options.schedule(&mut model, name, tail)?;
    println!("audit={name} m1_tail={tail}");
    let answer = benchmark(&mut model, &check, is_wide, 8, 0)?;
    println!("arithmetic_42={}", answer == [236812, 236778, 106]);
    if (options.sync.is_some() || options.short) && answer != [236812, 236778, 106] {
      mismatch = Some("arithmetic");
      break;
    }
    let mut audit = Snapshot::new();
    let (probe, _) = model.generate(&prompt, Mode::Forced(&forced), is_wide, Some(&mut audit))?;
    println!("forced={is_wide} predicted={:?}", probe.ids);
    audit.save(&out.join(name))?;
    if (compare && name == "wide") || (compare_history && name == baseline_name) {
      baseline = Some((audit, probe.ids));
    } else if name == "active" || compare_history {
      let equal = baseline.as_ref() == Some(&(audit, probe.ids));
      if compare_history {
        println!("{baseline_name}_{name}_equal={equal}");
      } else {
        println!("wide_active_equal={equal}");
      }
      if !equal {
        mismatch = Some(if compare_history {
          "history_snapshot"
        } else {
          "active_snapshot"
        });
        break;
      }
    }
  }
  if options.prompts.is_some() && wide_root.is_some() {
    modes.retain(|&(_, is_wide, _)| is_wide);
  }
  let mut reference = BTreeMap::new();
  'measure: for repeat in 1..=repeats {
    if mismatch.is_some() {
      break;
    }
    for (index, input, limit) in limits.scheduled(&inputs, limit) {
      // Reset can leave different physical prefixes depending on the preceding request.
      // Run the first arm once untimed so both measured arms follow the same input,
      // shape, logical KV length and output sequence.
      if compare_joint {
        let (name, is_wide, tail) = modes[0];
        options.schedule(&mut model, name, tail)?;
        let (warm, _) = model.generate(input, Mode::Generate(limit), is_wide, None)?;
        println!(
          "primed={index} schedule={name} output_tokens={}",
          warm.ids.len()
        );
        if reference
          .insert((name, index), warm.ids.clone())
          .is_some_and(|old| old != warm.ids)
        {
          mismatch = Some("history_generation");
          break 'measure;
        }
      }
      for &(name, is_wide, tail) in &modes {
        options.schedule(&mut model, name, tail)?;
        println!("trial={index} schedule={name} m1_tail={tail}");
        let answer = benchmark(&mut model, input, is_wide, limit, repeat)?;
        if reference
          .insert((name, index), answer.clone())
          .is_some_and(|prev| prev != answer)
        {
          if compare_joint {
            mismatch = Some("history_generation");
            break 'measure;
          }
          return Err("Inconsistent Gemma predictions on repeated requests".into());
        }
        if compare_history
          && reference
            .iter()
            .any(|((_, i), ids)| *i == index && *ids != answer)
        {
          mismatch = Some("history_generation");
          break 'measure;
        }
        if compare
          && matches!(name, "wide" | "active")
          && reference
            .get(&(if name == "wide" { "active" } else { "wide" }, index))
            .is_some_and(|other| *other != answer)
        {
          mismatch = Some("active_generation");
          break 'measure;
        }
      }
    }
    modes.reverse();
  }
  drop(model);
  for graph in wide.into_values().chain(narrow.into_values()) {
    graph.close()?
  }
  if let Some(reason) = mismatch {
    println!("e4b_validation=failed reason={reason}");
  } else if options.sync.is_some() || options.short {
    println!("e4b_validation=passed");
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn paired_options_require_explicit_comparisons_and_known_physical_widths() {
    let parse = |args: &[&str]| {
      let args = args.iter().copied().map(OsString::from).collect::<Vec<_>>();
      Options::parse(&args).map(|o| (o.short, o.sync == Some(KvSync::Compare), o.tail))
    };
    let options = [
      "--kv-sync",
      "compare",
      "--wide-capacity",
      "512",
      "--m1-tail",
      "1",
    ];
    assert_eq!(parse(&options).unwrap(), (true, true, Some(1)));
    assert!(parse(&["--kv-sync", "compare", "--m1-tail-only", "1"]).is_err());
    assert!(parse(&["--kv-sync", "active", "--kv-sync", "compare"]).is_err());
    assert!(parse(&["--wide-capacity", "256"]).is_err());
    assert!(parse(&["--kv-sync", "auto"]).is_err());
    assert!(parse(&["--history-policy", "compare", "--kv-sync", "active"]).is_ok());
    assert!(parse(&["--history-policy", "joint-compare"]).is_err());
    assert!(parse(&[
      "--history-policy",
      "joint-compare",
      "--kv-sync",
      "active",
      "--m1-tail-only",
      "1",
    ])
    .is_ok());
    assert!(parse(&["--history-policy", "reuse", "--kv-sync", "compare"]).is_err());
    assert!(parse(&[
      "--history-policy",
      "reuse",
      "--kv-sync",
      "active",
      "--wide-capacity",
      "512"
    ])
    .is_err());
    let short = "gemma4-e4b-c512-w4a16-v1 128 producers";
    let mut profile = TextProfile::parse("specferry-gemma4-e4b-c2048-w4a16-v1").unwrap();
    assert!(parse_bank(short, profile).is_err());
    profile.capacity = 512;
    assert_eq!(
      parse_bank(short, profile).unwrap(),
      (128, Ports::ProducersOnly)
    );
  }

  #[test]
  fn paired_placement_needs_both_complete_banks() {
    let mut plan = String::from("test\n");
    for i in 0..42 {
      let name = format!("layer-{i:02}/attention");
      plan.push_str(&format!("{name}\t1\t2\nwide/{name}\t3\t6\n"));
    }
    let map = paired_locations(&plan, "test").unwrap();
    assert_eq!(map["wide/layer-04/attention"], (3, 6));
    assert!(paired_locations(&plan, "other").is_err());
    assert!(paired_locations(&plan.replace("\t6\n", "\t8\n"), "test").is_err());
    assert!(paired_locations(&plan.replace("wide/", ""), "test").is_err());
    assert!(paired_locations(&plan.replace("41/", "42/"), "test").is_err());
  }

  #[test]
  fn long_reader_placement_only_changes_three_wide_graphs() {
    for (precision, target) in [
      (Precision::W4A16, 0),
      (Precision::W6A16, 0),
      (Precision::W8A16, 4),
    ] {
      let profile = TextProfile {
        model: TextModel::Gemma4,
        capacity: 1024,
        precision,
      };
      let short = TextProfile {
        capacity: 512,
        ..profile
      };
      for i in 0..42 {
        let default = (i % 4) as u32;
        let wide = match i {
          21 | 32 => target,
          33 => 3,
          _ => default + 4,
        };
        assert_eq!(layer_core(i, false, profile), default);
        assert_eq!(layer_core(i, true, short), default + 4);
        assert_eq!(layer_core(i, true, profile), wide);
      }
    }
  }

  #[test]
  fn capacities_and_reader_banks_must_agree() {
    let c128_profile = TextProfile::parse("specferry-gemma4-e4b-c128-w4a16-v1").unwrap();
    let c512_profile = TextProfile::parse("specferry-gemma4-e4b-c512-w4a16-v1").unwrap();
    let c128 = "gemma4-e4b-c128-w4a16-v1 48 packed";
    let pilot = "gemma4-e4b-c512-w4a16-v1 128 packed";
    let w6 = TextProfile::parse("specferry-gemma4-e4b-c512-w6a16-v1").unwrap();
    assert!(parse_bank(pilot, w6).is_err());
    assert!(parse_bank("gemma4-e4b-c512-w6a16-v1 128 producers", w6).is_ok());
    let mixed = "gemma4-e4b-c512-w4a16-v1 128 producers";
    assert_eq!(parse_bank(c128, c128_profile).unwrap(), (48, Ports::Packed));
    assert!(parse_bank(c128, c512_profile).is_err());
    assert!(parse_bank(pilot, c128_profile).is_err());
    let wide = parse_bank(pilot, c512_profile).unwrap();
    assert!(wide_layout(wide, Ports::Packed, None, 512).is_err());
    let overlay = Some((128, Ports::Separate));
    let ports = wide_layout(wide, Ports::Packed, overlay, 512).unwrap();
    assert_eq!(ports, Ports::ProducersOnly);
    assert!(wide_layout(wide, Ports::Packed, Some((64, Ports::Separate)), 512).is_err());
    assert_eq!(
      wide_layout(
        parse_bank(mixed, c512_profile).unwrap(),
        Ports::Packed,
        None,
        512
      )
      .unwrap(),
      ports
    );
  }
}
