//! Single-token mixture-of-experts diagnostic with a fixed routed and shared layer.
use super::{save_results, SAMPLE_COUNT, TIMED_ROUNDS};
use specferry_rk1828::finite_fp16;
use specferry_rk1828::graph::{Graph, Port};
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

const ROW: usize = 2048 * 2;

struct Projection<'a> {
    graph: &'a Graph,
    input: Port<'a>,
    output: Port<'a>,
}

impl Projection<'_> {
    fn execute(&self, samples: &[u8], outputs: &mut [u8]) -> Result<(), String> {
        for (input, output) in samples.chunks_exact(ROW).zip(outputs.chunks_exact_mut(ROW)) {
            self.input.write_row(input)?;
            self.graph.run()?;
            self.output.read_row(output)?;
        }
        Ok(())
    }

    // Sum only the synchronous calls on the same input sequence. Keep these
    // extra timestamps out of the complete collection measurement.
    fn graph_time(&self, samples: &[u8], outputs: &mut [u8]) -> Result<Duration, String> {
        let mut elapsed = Duration::ZERO;
        for (input, output) in samples.chunks_exact(ROW).zip(outputs.chunks_exact_mut(ROW)) {
            self.input.write_row(input)?;
            let start = Instant::now();
            self.graph.run()?;
            elapsed += start.elapsed();
            self.output.read_row(output)?;
        }
        Ok(elapsed)
    }
}

pub(super) fn measure(
    device: &OsStr,
    model: &Path,
    samples: &Path,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    let samples = fs::read(samples)?;
    if samples.len() != SAMPLE_COUNT * ROW || !finite_fp16(&samples) {
        return Err("Expected 16 finite FP16 MoE input rows".into());
    }
    if output.try_exists()? {
        return Err("MoE output path already exists".into());
    }
    let graph = Graph::open(device, model, 1, 1, 0)?;
    let mask = graph.core_mask();
    println!("compiled_cores={} mask={mask:#04x}", mask.count_ones());
    let projection = Projection {
        graph: &graph,
        input: graph.bind("hidden", false, ROW)?,
        output: graph.bind("output", true, ROW)?,
    };
    let mut reference = vec![0; samples.len()];
    projection.execute(&samples, &mut reference)?;
    if !finite_fp16(&reference) {
        return Err("Nonfinite MoE output".into());
    }
    let mut actual = vec![0; samples.len()];
    let mut timings = Vec::with_capacity(TIMED_ROUNDS);
    for _ in 0..TIMED_ROUNDS {
        let start = Instant::now();
        projection.execute(&samples, &mut actual)?;
        let wall = start.elapsed();
        if actual != reference {
            return Err("MoE output changed during the complete collection".into());
        }
        let graph_time = projection.graph_time(&samples, &mut actual)?;
        if actual != reference {
            return Err("MoE output changed during graph timing".into());
        }
        timings.push((wall, graph_time));
    }
    graph.close()?;
    save_results(output, &reference)?;
    println!("round,calls,wall_us,graph_us");
    for (index, (wall, graph)) in timings.iter().enumerate() {
        println!(
            "{},{SAMPLE_COUNT},{:.3},{:.3}",
            index + 1,
            wall.as_secs_f64() * 1e6,
            graph.as_secs_f64() * 1e6,
        );
    }
    Ok(())
}
