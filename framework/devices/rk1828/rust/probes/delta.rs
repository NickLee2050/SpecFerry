use specferry_rk1828::graph::Graph;
use specferry_rk1828::qwen4_delta_layer::DeltaLayer;
use specferry_rk1828::runtime::tensor::read_f32;
use specferry_rk1828::runtime::tensor::save_results;
use std::error::Error;
use std::ffi::OsString;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const ROW_BYTES: usize = 8192 * 2;
const USAGE: &str = "Usage: specferry_rk1828_delta DEVICE PRE_DIR POST_DIR HOST_WEIGHTS.f32 FIXTURE_DIR OUTPUT.fp16";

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
    save_results(Path::new(output), &results)?;
    println!(
        "calls={} layer_wall_us={:.3}",
        inputs.len() / ROW_BYTES,
        elapsed.as_secs_f64() * 1e6
    );
    Ok(())
}

fn main() -> ExitCode {
    specferry_rk1828::runtime::main_entry(USAGE, run)
}
