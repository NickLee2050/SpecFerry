//! Isolated C512 row measurements on already verified Qwen3.5 and Gemma4 packages.
//! The board supervisor supplies placement, free workspace and checksum checks.
//! Validate the entire list before any device call, including for a mixed manifest.
use specferry_rk1828::graph::{Graph, TensorLayout};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::time::Instant;

const DEVICE: &str = "0000:01:00.0";
const MIB: u64 = 1 << 20;

struct Probe<'a> {
    path: &'a Path,
    kind: &'a str,
    dims: [usize; 6],
}

fn validate_shape(kind: &str, dims: [usize; 6]) -> Result<(), String> {
    let [rows, hidden, bundle, history, output, cost] = dims;
    if !(1..512 * MIB as usize).contains(&cost) {
        return Err("Graph outside the single-probe workspace budget".into());
    }
    match (kind, rows, hidden, bundle, history, output) {
        ("attention", 1, 2816, 3840, 256, 6912)
        | ("attention", 1, 2816, 4352, 512, 4864)
        | ("attention", 1 | 64 | 128, 4096, 4736, 256, 6144)
        | ("projection", 64 | 128, 4096, 4096, 0, 12352)
        | ("output", 64 | 128, 4096, 4096, 0, 4096) => Ok(()),
        ("attention", _, 2816, ..) => {
            Err("Wide Gemma4 MoE probe held after device execution failure".into())
        }
        _ => Err(format!("Unsupported C512 {kind} dimensions {dims:?}")),
    }
}

impl<'a> Probe<'a> {
    fn parse(line: &'a str) -> Result<Self, String> {
        Self::parse_for(line, false)
    }

    fn parse_for(line: &'a str, grouped: bool) -> Result<Self, String> {
        let mut fields = line.split_whitespace();
        let path = Path::new(fields.next().ok_or("Missing graph directory")?);
        let kind = path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or("Missing graph type")?;
        let mut dims = [0; 6];
        for value in &mut dims {
            *value = fields
                .next()
                .ok_or("Missing dimension")?
                .parse()
                .map_err(|_| "Invalid dimension")?;
        }
        if grouped {
            // The supervisor derives this marker from the verified export metadata.
            // Never allow the ordinary queue to opt in through a manifest alone.
            if fields.next() != Some("w6-group8")
                || kind != "attention"
                || dims[..5] != [16, 2816, 3840, 256, 6912]
                || !(1..512 * MIB as usize).contains(&dims[5])
            {
                return Err(
                    "Expected an isolated W6 local M16 probe with eight experts per group".into(),
                );
            }
        } else {
            validate_shape(kind, dims).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        if fields.next().is_some() {
            return Err("Extra manifest field".into());
        }
        // A local envelope for these small single-core probes, not an RKNN hardware limit.
        for (file, limit) in [("model.rknn", MIB), ("model.weight", 1024 * MIB)] {
            let model = path.join(file);
            let meta = fs::metadata(&model).map_err(|e| format!("{}: {e}", model.display()))?;
            if !meta.is_file() || !(1..=limit).contains(&meta.len()) {
                return Err(format!("{} outside the probe file budget", model.display()));
            }
        }
        Ok(Self { path, kind, dims })
    }

    fn execute(&self) -> Result<(), String> {
        let inputs = if self.kind == "projection" { 1 } else { 2 };
        eprintln!(
            "open device={DEVICE} core=0 graph={} dims={:?}",
            self.path.display(),
            self.dims
        );
        let graph = Graph::open(OsStr::new(DEVICE), self.path, inputs, 1, 0)?;
        let result = sample(&graph, self.kind, &self.dims);
        let close = graph.close();
        match (result, close) {
            (Err(run), Err(close)) => Err(format!("{run}, close also failed: {close}")),
            (Err(run), _) => Err(run),
            (_, close) => close,
        }
    }
}

fn run_once(graph: &Graph, index: usize) -> Result<u128, String> {
    let start = Instant::now();
    let result = graph.run();
    let ns = start.elapsed().as_nanos();
    result.map_err(|e| format!("execution={index} elapsed_ns={ns}: {e}"))?;
    Ok(ns)
}
fn sample(g: &Graph, kind: &str, dims: &[usize]) -> Result<(), String> {
    let (rows, hidden, width, hist, out) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
    let mut values = vec![0u16; rows * width];
    for (i, row) in values.chunks_exact_mut(width).enumerate() {
        for (j, item) in row[..hidden].iter_mut().enumerate() {
            *item = 0x2800
                + ((i * 91 + j * 139) % 1024) as u16
                + if (i + j) % 3 == 0 { 0x8000 } else { 0 };
        }
        if hist != 0 {
            let rotary = (width - hidden - 512) / 2;
            row[hidden..hidden + rotary].fill(0x3c00);
            row[width - 512..width - rows].fill(0xf0e2);
            row[width - rows + i + 1..].fill(0xf0e2);
        }
    }
    let shape = [1, rows as u32, width as u32];
    g.bind_fp16_tensor(
        if hist == 0 { "hidden" } else { "bundle" },
        false,
        TensorLayout::Undefined,
        &shape,
    )?
    .write(&values)?;
    if hist != 0 {
        g.bind_fp16_tensor(
            "history",
            false,
            TensorLayout::Nc1hwc2,
            &[1, 1, (512 - rows) as u32, hist as u32, 16],
        )?
        .write(&vec![0; (512 - rows) * hist * 16])?;
    } else if kind == "output" {
        g.bind_fp16_tensor("mixed", false, TensorLayout::Undefined, &shape)?
            .write(&values)?;
    }
    let port = g.bind_fp16_tensor(
        if kind == "projection" {
            "projection"
        } else {
            "result"
        },
        true,
        TensorLayout::Undefined,
        &[1, rows as u32, out as u32],
    )?;
    let mut reference = vec![0u16; rows * out];
    eprintln!("phase=warmup");
    run_once(g, 0)?;
    port.read(&mut reference)?;
    if !reference.iter().all(|x| x & 0x7c00 != 0x7c00) || reference.iter().all(|x| *x & 0x7fff == 0)
    {
        return Err("Non-finite or all-zero warmup output".into());
    }
    let mut check = vec![0u16; rows * out];
    let mut times = [0u128; 5];
    for (i, ns) in times.iter_mut().enumerate() {
        *ns = run_once(g, i + 1)?;
    }
    port.read(&mut check)?;
    if check != reference {
        return Err("Repeated output differs from the warmup".into());
    }
    times.sort_unstable();
    println!(
        "synthetic median_ns={} repeat_exact=true finite=true nonzero=true",
        times[2]
    );
    Ok(())
}

fn parse_manifest(text: &str, grouped: bool) -> Result<Vec<Probe<'_>>, String> {
    if grouped {
        if text.lines().count() != 1 {
            return Err("Run the grouped probe alone".into());
        }
        return Ok(vec![Probe::parse_for(text, true)?]);
    }
    let probes = text
        .lines()
        .map(Probe::parse)
        .collect::<Result<Vec<_>, _>>()?;
    if probes.is_empty() {
        return Err("Empty manifest".into());
    }
    Ok(probes)
}

fn main() -> Result<(), String> {
    let mut args = env::args_os().skip(1).peekable();
    let grouped = args.next_if(|flag| flag == "--grouped-moe").is_some();
    let manifest = args
        .next()
        .ok_or("Expected [--grouped-moe] MANIFEST [--check-only]")?;
    let offline = match args.next() {
        Some(flag) if flag == "--check-only" => true,
        None => false,
        _ => return Err("Expected MANIFEST [--check-only]".into()),
    };
    if args.next().is_some() {
        return Err("Unexpected argument".into());
    }
    let text = fs::read_to_string(manifest).map_err(|e| e.to_string())?;
    let probes = parse_manifest(&text, grouped)?;
    println!("checked={} device_graphs=unopened", probes.len());
    if !offline {
        for probe in probes {
            probe.execute()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_mode_needs_a_single_tagged_graph() {
        let probe = "layer/attention 16 2816 3840 256 6912 395609088";
        assert!(parse_manifest(probe, true).is_err());
        assert!(parse_manifest(&format!("{probe} w6-group8"), false).is_err());
        assert!(parse_manifest(&format!("{probe} w6-group8\n{probe} w6-group8"), true).is_err());
    }
    #[test]
    fn wide_moe_is_held_even_when_workspace_fits() {
        for rows in [8, 16] {
            assert!(validate_shape("attention", [rows, 2816, 3840, 256, 6912, 478311936]).is_err());
            assert!(validate_shape("attention", [rows, 2816, 4352, 512, 4864, 502929920]).is_err());
        }
        assert!(validate_shape("attention", [1, 2816, 3840, 256, 6912, 399243776]).is_ok());
    }
    #[test]
    fn rejects_mismatched_rotary_and_extra_fields() {
        assert!(validate_shape("attention", [128, 4096, 4736, 256, 6144, 1000000]).is_ok());
        assert!(validate_shape("attention", [128, 4096, 4352, 256, 6144, 1000000]).is_err());
        assert!(Probe::parse("layer/attention 1 2816 3840 256 6912 400000000 ignored").is_err());
    }
}
