//! Gemma4-12B. Admit the whole mixed placement before opening any graph.
use super::{benchmark, Gemma, Graphs, Options, Snapshot};
use specferry_rk1828::graph::Graph;
use specferry_rk1828::runtime::{
    generation::Mode,
    package::{numbers, open, requests, FOUR_CARD_ORDER},
    requests::RequestOptions,
    Result,
};
use specferry_rk1828::text::{
    profile::{Precision, TextProfile},
    TextModel,
};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MIB: u64 = 1 << 20;

struct Placement {
    capacity: usize,
    shape_pair: bool,
    precision: &'static str,
    rows: usize,
    packed: bool,
    prefill_only: bool,
    resident: bool,
    head_count: usize,
    graphs: BTreeMap<String, (usize, u32, u64)>,
    weight_bytes: u64,
}

impl Placement {
    fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let header: Vec<_> = lines
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        let [identity, mode, width, layout, profile @ ..] = header.as_slice() else {
            return Err("Expected a Gemma4-12B bank".into());
        };
        let rows = width.parse()?;
        let deployment = TextProfile::parse(identity)?;
        let shape_pair = profile == ["pair4"];
        if deployment.model != TextModel::Gemma4Unified
            || !(deployment.supports_wide(rows)
                || (shape_pair
                    && deployment.capacity >= 512
                    && matches!(deployment.precision, Precision::W6A16 | Precision::W8A16)))
            || !matches!(*mode, "prefill" | "generate")
            || !matches!(*layout, "packed" | "separate")
        {
            return Err("Unknown Gemma4-12B schedule".into());
        }
        let prefill_only = *mode == "prefill";
        let resident = !profile.is_empty();
        let head_count = match profile {
            [] | ["resident4"] | ["pair4"] => 4,
            ["resident8"] => 8,
            _ => return Err("Unknown placement profile".into()),
        };
        if resident && (rows != 128 || prefill_only || *layout != "packed") {
            return Err("Resident profile requires packed M128 generation".into());
        }
        let mut graphs = BTreeMap::new();
        let mut costs = [[0u64; 8]; 4];
        let mut weight_bytes = 0;
        for line in lines {
            let fields: Vec<_> = line.split('\t').collect();
            let [name, card, core, cost, weight] = fields.as_slice() else {
                return Err("Malformed Gemma graph entry".into());
            };
            let card: usize = card.parse()?;
            let core: u32 = core.parse()?;
            let cost: u64 = cost.parse()?;
            let weight: u64 = weight.parse()?;
            if card >= 4
                || core >= 8
                || weight == 0
                || weight > 1024 * MIB
                || cost < weight
                || cost >= 512 * MIB
                || graphs
                    .insert(name.to_string(), (card, core, weight))
                    .is_some()
            {
                return Err("Invalid or duplicate Gemma graph".into());
            }
            costs[card][core as usize] += cost;
            weight_bytes += weight;
        }
        let (core_limit, card_limit) = if resident { (550, 4850) } else { (512, 4083) };
        for usage in costs {
            if usage.iter().any(|&n| n >= core_limit * MIB)
                || usage.iter().sum::<u64>() + 768 * MIB >= card_limit * MIB
            {
                return Err("Combined Gemma placement exceeds core or card budget".into());
            }
        }
        let mut count = 0;
        let mut wide_count = 0;
        for index in 0..head_count {
            if graphs.get(&format!("head{index}")).map(|g| g.0) != Some(index * 4 / head_count) {
                return Err("Missing or misplaced vocabulary slice".into());
            }
            count += 1;
        }
        let mut wide_per_card = [0; 4];
        for i in 0..48 {
            let name = format!("layer-{i:02}/attention");
            let wide = graphs.get(&format!("wide/{name}"));
            let single = graphs.get(&name);
            let needs_single = !prefill_only || wide.is_none();
            if single.is_some() != needs_single
                || [single, wide].into_iter().flatten().any(|g| g.0 != i / 12)
            {
                return Err(format!("Invalid layer set for {name}").into());
            }
            wide_count += usize::from(wide.is_some());
            if shape_pair && wide.is_some() {
                return Err("A shape pair cannot have a second set of weights".into());
            }
            wide_per_card[i / 12] += usize::from(wide.is_some());
            count += usize::from(single.is_some()) + usize::from(wide.is_some());
        }
        if count != graphs.len() || (!shape_pair && wide_count == 0) {
            return Err("Unexpected graph set or missing wide layers".into());
        }
        if resident && !shape_pair && wide_per_card != [if head_count == 8 { 12 } else { 11 }; 4] {
            return Err("Unexpected resident layer count".into());
        }
        Ok(Self {
            capacity: deployment.capacity,
            shape_pair,
            precision: deployment.precision.label(),
            rows,
            packed: *layout == "packed",
            prefill_only,
            resident,
            head_count,
            graphs,
            weight_bytes,
        })
    }

    fn open(&self, root: &Path) -> Result<Graphs> {
        let mem = fs::read_to_string("/proc/meminfo")?;
        let available: u64 = mem
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))
            .and_then(|s| s.split_whitespace().next())
            .ok_or("Missing available memory")?
            .parse()?;
        // Sequential file loads release their temporary weight buffers. The
        // supervised resident profiles check host peaks independently of DDR.
        let required = if self.resident {
            (12 * 1024 * MIB).max(self.weight_bytes)
        } else {
            self.weight_bytes + 3072 * MIB
        };
        if available * 1024 <= required {
            return Err("Insufficient host memory for Gemma weights and staging".into());
        }
        for (name, (_, _, size)) in &self.graphs {
            let dir = root.join(name);
            if fs::metadata(dir.join("model.weight"))?.len() != *size
                || fs::metadata(dir.join("model.rknn"))?.len() == 0
            {
                return Err(format!("Incomplete graph {name}").into());
            }
        }
        let mut graphs = Graphs::new();
        for (name, &(card, core, _)) in &self.graphs {
            if self.shape_pair && name.starts_with("layer-") {
                let graph =
                    Graph::open_pair(FOUR_CARD_ORDER[card].as_ref(), &root.join(name), 2, 1, core)?;
                graphs.insert(name.clone(), graph);
                continue;
            }
            let (inputs, outputs) = if name.starts_with("head") {
                (1, 1)
            } else if name.starts_with("wide/") && self.packed {
                (2, 1)
            } else {
                (6, 3)
            };
            graphs.insert(
                name.clone(),
                open(root, name, FOUR_CARD_ORDER[card], inputs, outputs, core)?,
            );
        }
        Ok(graphs)
    }
}

pub(super) fn run(args: &[OsString]) -> Result<()> {
    let (args, request_options) = RequestOptions::split(args)?;
    if args.len() < 6 || args[5] != "--greedy" {
        return Err(super::USAGE.into());
    }
    let extra = &args[6..];
    let (audit_args, rest) = match extra {
        [marker, id, dir, rest @ ..] if marker == "--audit" => (Some((id, dir)), rest),
        _ => (None, extra),
    };
    let options = Options::parse(rest)?;
    let root = Path::new(&args[1]);
    let plan = Placement::parse(&fs::read_to_string(root.join("placement.tsv"))?)?;
    let prompt = numbers::<u32>(&fs::read_to_string(&args[2])?)?;
    let limit = args[3].to_str().ok_or("Expected token limit")?.parse()?;
    let repeats: usize = args[4].to_str().ok_or("Expected repeat count")?.parse()?;
    if !(1..=4).contains(&repeats)
        || options.readers.is_some()
        || (plan.prefill_only && (limit != 1 || audit_args.is_some() || options.tail.is_some()))
        || options.tail.is_some_and(|n| n == 0 || n >= plan.rows)
    {
        return Err("Invalid Gemma4-12B generation options".into());
    }
    let policy = TextModel::Gemma4Unified.generation_policy(plan.capacity)?;
    let prompts = match options.prompts {
        Some(path) => requests(path)?,
        None => vec![prompt.clone()],
    };
    let limits = request_options.plan(&prompts, options.prompts.is_some(), limit)?;
    limits.validate_generation(&prompts, limit, policy)?;
    let audit = if let Some((id, dir)) = audit_args {
        let forced = [id.to_str().ok_or("Expected forced token")?.parse()?];
        policy.validate(&prompt, Mode::Forced(&forced))?;
        let output = Path::new(dir);
        fs::create_dir(output)?;
        Some((forced, output))
    } else {
        None
    };
    let start = Instant::now();
    let graphs = plan.open(root)?;
    let mut model = Gemma::unified(
        root,
        plan.capacity,
        plan.rows,
        plan.packed,
        plan.prefill_only,
        plan.head_count,
        plan.shape_pair,
        |name| graphs.get(name),
    )?;
    println!(
        "precision={} capacity={} rows={} prefill_only={} packed={} prepare_s={:.6} shape_pair={}",
        plan.precision,
        plan.capacity,
        plan.rows,
        plan.prefill_only,
        plan.packed,
        start.elapsed().as_secs_f64(),
        plan.shape_pair
    );
    if let Some((forced, output)) = audit {
        let cases = match options.tail {
            Some(n) => [(true, 0, "wide"), (true, n, "tail")],
            None => [(false, 0, "single"), (true, 0, "wide")],
        };
        for (wide, tail, label) in cases {
            model.set_m1_tail(tail)?;
            let mut state = Snapshot::new();
            let (probe, _) =
                model.generate(&prompt, Mode::Forced(&forced), wide, Some(&mut state))?;
            println!(
                "audit_wide={wide} m1_tail={tail} predictions={:?}",
                probe.ids
            );
            state.save(&output.join(label))?;
        }
    }
    for (index, ids, limit) in limits.scheduled(&prompts, limit) {
        let mut schedules = vec![0];
        if let Some(tail) = options.tail {
            if (1..=tail).contains(&(ids.len() % plan.rows)) {
                schedules.push(tail);
            }
        }
        let mut prior = vec![None; schedules.len()];
        for repeat in 1..=repeats {
            for slot in 0..schedules.len() {
                let arm = if repeat % 2 == 0 {
                    schedules.len() - 1 - slot
                } else {
                    slot
                };
                let tail = schedules[arm];
                model.set_m1_tail(tail)?;
                println!("trial={index} m1_tail={tail}");
                let generated = benchmark(&mut model, ids, true, limit, repeat)?;
                if prior[arm].as_ref().is_some_and(|p| p != &generated) {
                    return Err("Inconsistent Gemma4-12B predictions".into());
                }
                prior[arm] = Some(generated);
            }
        }
    }
    drop(model);
    for graph in graphs.into_values() {
        graph.close()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(mode: &str) -> String {
        let mut text = format!("specferry-gemma4-12b-c512-w4a16-v1 {mode} 128 packed\n");
        for card in 0..4 {
            text.push_str(&format!("head{card}\t{card}\t7\t100\t80\n"));
        }
        for i in 0..48 {
            let entry = format!("layer-{i:02}/attention\t{}\t{}\t100\t80\n", i / 12, i % 8);
            if mode == "generate" || i % 6 != 5 {
                text.push_str(&entry);
            }
            if i % 6 == 5 {
                text.push_str("wide/");
                text.push_str(&entry);
            }
        }
        text
    }

    #[test]
    fn mixed_generation_keeps_a_complete_decode_bank() {
        let text = manifest("generate");
        let mixed = Placement::parse(&text).unwrap();
        assert_eq!(mixed.graphs.len(), 60);
        assert_eq!(mixed.weight_bytes, 60 * 80);
        assert!(!mixed.prefill_only);
        let ttft = manifest("prefill");
        assert_eq!(Placement::parse(&ttft).unwrap().graphs.len(), 52);
        assert!(Placement::parse(&ttft.replace("prefill", "generate")).is_err());
        assert!(Placement::parse(&text.replace("generate", "prefill")).is_err());
    }

    #[test]
    fn shape_pairs_use_one_graph_per_layer_and_four_heads() {
        let mut text =
            String::from("specferry-gemma4-12b-c512-w6a16-v1 generate 128 packed pair4\n");
        for card in 0..4 {
            text.push_str(&format!("head{card}\t{card}\t7\t100\t80\n"));
        }
        for i in 0..48 {
            text.push_str(&format!(
                "layer-{i:02}/attention\t{}\t{}\t100\t80\n",
                i / 12,
                i % 8
            ));
        }
        let plan = Placement::parse(&text).unwrap();
        assert_eq!(plan.precision, "W6A16");
        assert_eq!(plan.graphs.len(), 52);
        assert!(plan.shape_pair);
        let w8 = Placement::parse(&text.replace("w6a16", "w8a16")).unwrap();
        assert_eq!(w8.precision, "W8A16");
        for invalid in [
            text.replace("128 packed", "64 packed"),
            text.replace("packed", "separate"),
            text.replace("generate", "prefill"),
            text.replace("w6a16", "w8a16").replace(" pair4", ""),
            format!("{text}wide/layer-00/attention\t0\t0\t100\t80\n"),
        ] {
            assert!(Placement::parse(&invalid).is_err());
        }
    }

    #[test]
    fn resident_profiles_enforce_layer_coverage_and_slice_ownership() {
        let mut text =
            String::from("specferry-gemma4-12b-c512-w4a16-v1 generate 128 packed resident8\n");
        for i in 0..8 {
            text.push_str(&format!("head{i}\t{}\t0\t100\t80\n", i / 2));
        }
        for i in 0..48 {
            let entry = format!("layer-{i:02}/attention\t{}\t{}\t100\t80\n", i / 12, i % 8);
            text.push_str(&entry);
            text.push_str(&format!("wide/{entry}"));
        }
        let full = Placement::parse(&text).unwrap();
        assert_eq!(full.head_count, 8);
        assert_eq!(full.graphs.len(), 104);
        for invalid in [
            text.replace("head1\t0", "head1\t1"),
            text.replace("resident8", "resident4"),
            text.replace("w4a16", "w6a16"),
            text.replace("128 packed", "64 packed"),
            text.replace("wide/layer-00/attention\t0\t0\t100\t80\n", ""),
            text.replace("\t100\t80", "\t134217728\t80"),
        ] {
            assert!(Placement::parse(&invalid).is_err());
        }
    }

    #[test]
    fn malformed_or_over_budget_placements_fail_before_open() {
        let text = manifest("generate");
        for invalid in [
            text.replace("layer-00/attention", "layer-01/attention"),
            text.replace("layer-00/attention\t0", "layer-00/attention\t3"),
            text.replace("\t100\t80", "\t75\t80"),
            text.replace("\t100\t80", "\t268435456\t80"),
            text.replace("128 packed", "512 packed"),
        ] {
            assert!(Placement::parse(&invalid).is_err());
        }
    }
}
