use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_delta_layer::DeltaLayer;
use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const ROW_BYTES: usize = 8192 * 2;
const USAGE: &str = "Usage: specferry_rk1828_delta DEVICE PRE_DIR POST_DIR HOST_WEIGHTS.f32 FIXTURE_DIR OUTPUT.fp16";

fn read_f32(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let data = fs::read(path)?;
    if data.len() % 4 != 0 {
        return Err(format!("{} has a trailing partial FP32 value", path.display()).into());
    }
    Ok(data
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

fn run(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let [device, pre, post, weights, fixture, output] = args else {
        return Err(USAGE.into());
    };
    let fixture = Path::new(fixture);
    let inputs = fs::read(fixture.join("hidden-rows.f16"))?;
    if inputs.is_empty() || inputs.len() % ROW_BYTES != 0 {
        return Err("Invalid hidden input size".into());
    }
    let host_weights = read_f32(Path::new(weights))?;
    let pre = Graph::open(device, Path::new(pre), 1, 2, 0)?;
    let post = Graph::open(device, Path::new(post), 3, 1, 0)?;
    let mut layer = DeltaLayer::new(&pre, &post, &host_weights)?;
    let past_convolution = fixture.join("past-convolution.f32");
    let past_recurrent = fixture.join("past-recurrent.f32");
    if past_convolution.try_exists()? || past_recurrent.try_exists()? {
        let convolution = read_f32(&past_convolution)?;
        let recurrent = read_f32(&past_recurrent)?;
        layer.restore(&convolution, &recurrent)?;
    }
    let mut results = vec![0; inputs.len()];
    let start = Instant::now();
    for (input, output) in inputs
        .chunks_exact(ROW_BYTES)
        .zip(results.chunks_exact_mut(ROW_BYTES))
    {
        layer.run(input, output)?;
    }
    let elapsed = start.elapsed();
    drop(layer);
    post.close()?;
    pre.close()?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&results)?;
    file.sync_all()?;
    println!(
        "calls={} layer_wall_us={:.3}",
        inputs.len() / ROW_BYTES,
        elapsed.as_secs_f64() * 1e6
    );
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
