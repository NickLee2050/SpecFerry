use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_attention_graph::{
    AttentionLayer, AttentionStep, KvMode, ATTENTION_BYTES, CAPACITY, ROTARY_BYTES, STREAM_BYTES,
};
use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};
const USAGE: &str = "Usage:
  specferry_rk1828_attention DEVICE MODEL_DIR FIXTURE_DIR PREFIX_TOKENS OUTPUT_DIR [--attention-kv MODE]
  specferry_rk1828_attention chain DEVICE PRE CORE POST FIXTURE_DIR OUTPUT_DIR [--profile-kv] [--attention-kv MODE]
Modes: full, ranged";

fn read_words(path: &Path) -> Result<Vec<u16>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 2 != 0 {
        return Err(format!("{} has a trailing byte", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|value| u16::from_le_bytes([value[0], value[1]]))
        .collect())
}

fn write_words(path: &Path, words: &[u16]) -> Result<(), Box<dyn Error>> {
    let mut file = BufWriter::new(fs::File::create(path)?);
    for word in words {
        file.write_all(&word.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn run_core(arguments: &[OsString], mode: KvMode) -> Result<(), Box<dyn Error>> {
    let [device, model, fixture, prefix, output] = arguments else {
        return Err(USAGE.into());
    };
    let fixture = Path::new(fixture);
    let output = Path::new(output);
    let prefix: usize = prefix.to_str().ok_or("Invalid prefix count")?.parse()?;
    let hidden = fs::read(fixture.join("hidden.bin"))?;
    let cos = fs::read(fixture.join("cos.bin"))?;
    let sin = fs::read(fixture.join("sin.bin"))?;
    let rows = hidden.len() / ATTENTION_BYTES;
    if rows == 0
        || hidden.len() % ATTENTION_BYTES != 0
        || cos.len() != rows * ROTARY_BYTES
        || sin.len() != cos.len()
        || prefix > CAPACITY as usize - 1
        || rows > CAPACITY as usize - prefix
    {
        return Err("Invalid hidden or rotary fixture, or context capacity exceeded".into());
    }
    let graph = Graph::open(device, Path::new(model), 6, 3, 0)?;
    let mut step = AttentionStep::with_mode(&graph, mode)?;
    if prefix != 0 {
        let keys = read_words(&fixture.join("past_k.bin"))?;
        let values = read_words(&fixture.join("past_v.bin"))?;
        step.restore_prefix(prefix, &keys, &values)?;
    }

    let mut result = vec![0; hidden.len()];
    let mut execution = Duration::ZERO;
    for (index, (row, output)) in hidden
        .chunks_exact(ATTENTION_BYTES)
        .zip(result.chunks_exact_mut(ATTENTION_BYTES))
        .enumerate()
    {
        let rotary = index * ROTARY_BYTES..(index + 1) * ROTARY_BYTES;
        execution += step.run_capturing(row, &cos[rotary.clone()], &sin[rotary], output)?;
    }
    let (keys, values) = step.present();
    fs::create_dir(output)?;
    fs::write(output.join("attention.fp16"), &result)?;
    write_words(&output.join("present_k.fp16"), keys)?;
    write_words(&output.join("present_v.fp16"), values)?;
    if let Ok((final_keys, final_values, final_mask)) = step.next_inputs() {
        write_words(&output.join("next_past_k.fp16"), final_keys)?;
        write_words(&output.join("next_past_v.fp16"), final_values)?;
        write_words(&output.join("next_mask.fp16"), final_mask)?;
    }
    if prefix == CAPACITY as usize - 1 {
        let mut reset_output = vec![0; ATTENTION_BYTES];
        let extra = step.run(&hidden, &cos, &sin, &mut reset_output);
        if !matches!(extra, Err(message) if message == "Attention context capacity reached") {
            return Err("Expected a capacity error after the final attention row".into());
        }
        step.reset();
        step.run_capturing(&hidden, &cos, &sin, &mut reset_output)?;
        fs::write(output.join("reset_attention.fp16"), reset_output)?;
    }
    drop(step);
    graph.close()?;
    println!(
        "calls={rows} completed_graph_us={:.3}",
        execution.as_secs_f64() * 1e6
    );
    Ok(())
}

fn run_chain(arguments: &[OsString], mode: KvMode) -> Result<(), Box<dyn Error>> {
    let (arguments, profile) = match arguments {
        [rest @ .., flag] if flag == "--profile-kv" => (rest, true),
        _ => (arguments, false),
    };
    let [device, pre, core, post, fixture, output] = arguments else {
        return Err(USAGE.into());
    };
    let fixture = Path::new(fixture);
    let hidden = fs::read(fixture.join("hidden.f16"))?;
    let cos = fs::read(fixture.join("cos.f16"))?;
    let sin = fs::read(fixture.join("sin.f16"))?;
    let rows = hidden.len() / STREAM_BYTES;
    if rows < 2
        || rows > CAPACITY as usize
        || hidden.len() != rows * STREAM_BYTES
        || cos.len() != rows * ROTARY_BYTES
        || sin.len() != cos.len()
    {
        return Err("Invalid causal attention layer fixture".into());
    }
    let pre = Graph::open(device, Path::new(pre), 1, 2, 0)?;
    let core = Graph::open(device, Path::new(core), 6, 3, 0)?;
    let post = Graph::open(device, Path::new(post), 3, 1, 0)?;
    let mut layer = AttentionLayer::with_mode(&pre, &core, &post, mode)?;
    let mut result = vec![0; hidden.len()];
    let mut expected = vec![0; hidden.len()];
    let mut times = Vec::new();
    let mut resets = Vec::new();
    for pass in 0..=5 {
        if pass == 1 && profile {
            layer.enable_kv_profile();
        }
        let start = Instant::now();
        layer.reset();
        layer.initialize_kv()?;
        let reset = start.elapsed();
        let start = Instant::now();
        for (index, (row, output)) in hidden
            .chunks_exact(STREAM_BYTES)
            .zip(result.chunks_exact_mut(STREAM_BYTES))
            .enumerate()
        {
            let rotary = index * ROTARY_BYTES..(index + 1) * ROTARY_BYTES;
            layer.run(row, &cos[rotary.clone()], &sin[rotary], output)?;
        }
        let elapsed = start.elapsed();
        if pass == 0 {
            expected.copy_from_slice(&result);
        } else {
            if result != expected {
                return Err("Repeated layer replay after reset changed the output".into());
            }
            times.push(elapsed.as_secs_f64() * 1e3);
            resets.push(reset.as_secs_f64() * 1e3);
        }
    }
    println!(
        "mode={mode:?} rows={rows} elapsed_ms_per_pass={times:?} reset_ms_per_pass={resets:?}"
    );
    if let Some(profile) = layer.kv_profile() {
        println!(
            "kv_read_calls={} kv_read_bytes={} kv_read_ms={:.6} kv_write_calls={} kv_write_bytes={} kv_write_ms={:.6} kv_append_ms={:.6}",
            profile.read.calls,
            profile.read.bytes,
            profile.read.elapsed.as_secs_f64() * 1e3,
            profile.write.calls,
            profile.write.bytes,
            profile.write.elapsed.as_secs_f64() * 1e3,
            profile.append.as_secs_f64() * 1e3,
        );
    }
    drop(layer);
    post.close()?;
    core.close()?;
    pre.close()?;
    fs::create_dir(output)?;
    fs::write(Path::new(output).join("output.f16"), &result)?;
    Ok(())
}

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    let (arguments, mode) = KvMode::split_flag(arguments)?;
    match arguments {
        [command, rest @ ..] if command == "chain" => run_chain(rest, mode),
        _ => run_core(arguments, mode),
    }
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
