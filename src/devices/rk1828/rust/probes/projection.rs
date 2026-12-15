use specferry_rk1828::graph::Graph;
use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

mod moe;

const INPUT_BYTES: usize = 1024 * 2;
const OUTPUT_BYTES: usize = 3584 * 2;
const SAMPLE_COUNT: usize = 16;
const TIMED_ROUNDS: usize = 8;
const USAGE: &str =
    "Usage: specferry_rk1828_projection [--moe] DEVICE MODEL_DIR SAMPLES.bin OUTPUTS.bin
Default: 16 FP16 hidden-to-gate projections, 1024 to 3584 elements.
--moe: 16 FP16 hidden-to-output rows of 2048 elements, with separate graph and end-to-end timings.";

fn save_results(path: &Path, results: &[u8]) -> io::Result<()> {
    let mut result_file = OpenOptions::new().write(true).create_new(true).open(path)?;
    result_file.write_all(results)?;
    result_file.sync_all()
}

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    if let [mode, device, model, samples, outputs] = arguments {
        if mode == "--moe" {
            return moe::measure(
                device,
                Path::new(model),
                Path::new(samples),
                Path::new(outputs),
            );
        }
    }
    let [device, model_directory, samples_path, output_path] = arguments else {
        return Err(USAGE.into());
    };
    let samples = fs::read(samples_path)?;
    if samples.len() != SAMPLE_COUNT * INPUT_BYTES {
        return Err(
            format!("Expected {SAMPLE_COUNT} FP16 input rows of {INPUT_BYTES} bytes").into(),
        );
    }

    let graph = Graph::open(device, Path::new(model_directory), 1, 1, 0)?;
    let input = graph.bind("hidden", false, INPUT_BYTES)?;
    let output = graph.bind("gate", true, OUTPUT_BYTES)?;
    let mut results = vec![0; SAMPLE_COUNT * OUTPUT_BYTES];
    for (sample, result) in samples
        .chunks_exact(INPUT_BYTES)
        .zip(results.chunks_exact_mut(OUTPUT_BYTES))
    {
        input.write_row(sample)?;
        graph.run()?;
        output.read_row(result)?;
    }

    let mut timings = [Duration::ZERO; TIMED_ROUNDS];
    for elapsed in &mut timings {
        for sample in samples.chunks_exact(INPUT_BYTES) {
            input.write_row(sample)?;
            let start = Instant::now();
            graph.run()?;
            *elapsed += start.elapsed();
        }
    }
    graph.close()?;

    save_results(Path::new(output_path), &results)?;

    let mut report = BufWriter::new(io::stdout().lock());
    writeln!(report, "round,calls,completed_run_us")?;
    for (round, elapsed) in timings.iter().enumerate() {
        let elapsed_us = elapsed.as_secs_f64() * 1_000_000.0;
        writeln!(report, "{},{SAMPLE_COUNT},{elapsed_us:.3}", round + 1)?;
    }
    report.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    if arguments.len() == 1 && arguments[0] == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
