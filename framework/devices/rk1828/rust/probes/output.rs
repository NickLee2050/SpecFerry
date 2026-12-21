use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_output::{OutputHead, HIDDEN_BYTES, LOGIT_BYTES};
use specferry_rk1828::runtime::tensor::save_results;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str =
    "Usage: specferry_rk1828_output DEVICE MIXER_DIR HEAD_DIR HIDDEN_ROWS.bin LOGITS.bin";

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    let [device, mixer_dir, head_dir, hidden, logits_file] = arguments else {
        return Err(USAGE.into());
    };
    let hidden = fs::read(hidden)?;
    if hidden.is_empty() || hidden.len() % HIDDEN_BYTES != 0 {
        return Err("Expected complete Qwen4 output-head hidden rows".into());
    }
    let rows = hidden.len() / HIDDEN_BYTES;
    let output_bytes = rows
        .checked_mul(LOGIT_BYTES)
        .ok_or("Output size overflow")?;
    let mut logits = Vec::new();
    logits.try_reserve_exact(output_bytes)?;
    logits.resize(output_bytes, 0);
    let mixer = Graph::open(device, Path::new(mixer_dir), 1, 1, 0)?;
    let head = Graph::open(device, Path::new(head_dir), 1, 1, 0)?;
    let mut output = OutputHead::new(&mixer, &head)?;
    let mut ids = Vec::new();
    for (hidden, logits) in hidden
        .chunks_exact(HIDDEN_BYTES)
        .zip(logits.chunks_exact_mut(LOGIT_BYTES))
    {
        ids.push(output.run(hidden, logits)?);
    }
    drop(output);
    head.close()?;
    mixer.close()?;
    save_results(Path::new(logits_file), &logits)?;
    let mut report = io::stdout().lock();
    for id in ids {
        writeln!(report, "{id}")?;
    }
    Ok(())
}

fn main() -> ExitCode {
    specferry_rk1828::runtime::main_entry(USAGE, run)
}
