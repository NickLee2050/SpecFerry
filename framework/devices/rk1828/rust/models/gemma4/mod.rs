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
use specferry_rk1828::text::rows::e4b_rows;
use specferry_rk1828::text::TextModel;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

mod unified;
const HEAD_CORES: [u32; 4] = [3, 1, 0, 2];
pub(super) const USAGE: &str = concat!(
    "specferry_rk1828_gemma_generate BASE PACKED_M1_OR_DASH WIDE_OR_DASH ",
    "PROMPT_IDS CHECK_IDS FORCED_ID LIMIT REPEATS OUTPUT --greedy ",
    "[--shared-readers SEPARATE_WIDE] [--requests IDS] [--m1-tail N]\n",
    "specferry_rk1828_gemma_generate --unified PACKAGE IDS LIMIT REPEATS --greedy [--audit FORCED_ID OUTPUT] [--requests IDS] [--m1-tail N]\nAppend --request-caps N,N,... for independent prompts within the global limit.\nAppend --skip-duplicates to skip identical ID and cap pairs within this batch only."
);

#[derive(Default)]
struct Options<'a> {
    readers: Option<&'a Path>,
    prompts: Option<&'a Path>,
    tail: Option<usize>,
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
                Some("--m1-tail") if options.tail.is_none() => {
                    options.tail = Some(value.to_str().ok_or("Expected a tail length")?.parse()?);
                }
                _ => return Err(USAGE.into()),
            }
        }
        Ok(options)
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
        (Ports::Packed, Ports::Packed, Some((n, Ports::Separate))) if n == rows => {
            Ports::ProducersOnly
        }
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

// Match gemma_bank.paired_plan. At W8 the M1 layers leave too little space on core 0.
fn layer_core(index: usize, wide: bool, profile: TextProfile) -> u32 {
    match (wide, profile.capacity, index) {
        (true, 1024, 21 | 32) if profile.precision == Precision::W8A16 => 4,
        (true, 1024, 21 | 32) => 0,
        (true, 1024, 33) => 3,
        (true, _, _) => (index % 4) as u32 + 4,
        (false, _, _) => (index % 4) as u32,
    }
}

fn open_layers(
    root: &Path,
    ports: Ports,
    wide: bool,
    readers: Option<&Path>,
    profile: TextProfile,
) -> Result<Graphs> {
    let mut graphs = Graphs::new();
    for i in 0..42 {
        let card = i * 4 / 42;
        let core = layer_core(i, wide, profile);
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
        let name = format!("layer-{i:02}/attention");
        graphs.insert(
            name.clone(),
            open(source, &name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
        );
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
        gen.ids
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
        return Err(
            "Integrated M1 requires at least a C512 base without an external M1 bank".into(),
        );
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
            let wide = verify_bank(dir, profile)?;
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
    if options.tail.is_some_and(|n| n == 0 || n >= rows)
        || inputs
            .iter()
            .chain([&prompt, &check])
            .any(|x| x.len().div_ceil(rows) * rows > capacity)
    {
        return Err("Invalid tail length or padded Gemma capacity".into());
    }
    fs::create_dir(out)?;
    let start = Instant::now();
    let mut narrow = open_layers(single, ports, false, None, profile)?;
    narrow.insert(
        "ple".into(),
        open(root, "ple", FOUR_CARD_ORDER[0], 2, 1, 2)?,
    );
    for (i, card) in FOUR_CARD_ORDER.iter().enumerate() {
        let name = format!("head{i}");
        narrow.insert(name.clone(), open(root, &name, card, 1, 1, HEAD_CORES[i])?);
    }
    let mut wide = Graphs::new();
    let bank = if let Some(dir) = wide_root {
        wide = open_layers(dir, wide_ports, true, readers, profile)?;
        wide.insert("ple".into(), open(dir, "ple", FOUR_CARD_ORDER[0], 2, 1, 6)?);
        Some(Bank::bind(rows, wide_ports, |name| get(&wide, name))?)
    } else {
        None
    };
    let mut model = Gemma::new(root, capacity, ports, |name| get(&narrow, name), bank)?;
    println!(
        "precision={} capacity={capacity} packed={packed} rows={rows} wide_ports={wide_ports:?} prepare_s={:.6}",
        profile.precision.label(), start.elapsed().as_secs_f64()
    );
    // Compare short tails directly with padded wide Prefill, without
    // charging a full single-row Prefill for every long prompt.
    let mut modes = match options.tail {
        Some(n) => vec![("wide", true, 0), ("tail", true, n)],
        None if wide_root.is_some() => vec![("single", false, 0), ("wide", true, 0)],
        None => vec![("single", false, 0)],
    };
    for &(name, is_wide, tail) in &modes {
        model.set_m1_tail(tail)?;
        println!("audit={name} m1_tail={tail}");
        let answer = benchmark(&mut model, &check, is_wide, 8, 0)?;
        println!("arithmetic_42={}", answer == [236812, 236778, 106]);
        let mut audit = Snapshot::new();
        let (probe, _) =
            model.generate(&prompt, Mode::Forced(&forced), is_wide, Some(&mut audit))?;
        println!("forced={is_wide} predicted={:?}", probe.ids);
        audit.save(&out.join(name))?;
    }
    if options.prompts.is_some() && wide_root.is_some() {
        modes.retain(|&(_, is_wide, _)| is_wide);
    }
    let mut reference = BTreeMap::new();
    for repeat in 1..=repeats {
        for (index, input, limit) in limits.scheduled(&inputs, limit) {
            for &(name, is_wide, tail) in &modes {
                model.set_m1_tail(tail)?;
                println!("trial={index} schedule={name} m1_tail={tail}");
                let answer = benchmark(&mut model, input, is_wide, limit, repeat)?;
                if reference
                    .insert((name, index), answer.clone())
                    .is_some_and(|prev| prev != answer)
                {
                    return Err("Inconsistent Gemma predictions on repeated requests".into());
                }
            }
        }
        modes.reverse();
    }
    drop(model);
    for graph in wide.into_values().chain(narrow.into_values()) {
        graph.close()?
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
