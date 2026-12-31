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
  fn bind(graph: &Graph) -> Result<Projection<'_>, String> {
    Ok(Projection {
      graph,
      input: graph.bind("hidden", false, ROW)?,
      output: graph.bind("output", true, ROW)?,
    })
  }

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
  let projection = Projection::bind(&graph)?;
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

// Both contexts stay resident across the isolated and concurrent measurements.
// Each thread owns its graph. Closing either channel releases a waiting peer on error.
pub(super) fn pair(
  a: &OsStr,
  b: &OsStr,
  model: &Path,
  samples: &Path,
  golden: &Path,
) -> Result<(), Box<dyn Error>> {
  use std::sync::mpsc::sync_channel;
  let samples = fs::read(samples)?;
  let golden = fs::read(golden)?;
  if a == b
    || samples.len() != SAMPLE_COUNT * ROW
    || samples.len() != golden.len()
    || !finite_fp16(&samples)
    || !finite_fp16(&golden)
  {
    return Err("Expected distinct devices and 16 finite FP16 input and reference rows".into());
  }
  let measure = |projection: &Projection, output: &mut [u8]| {
    let start = Instant::now();
    projection.execute(&samples, output)?;
    let end = Instant::now();
    if output != golden.as_slice() {
      return Err("MoE result differs from the reference".to_string());
    }
    Ok((start, end))
  };
  let graph = Graph::open(a, model, 1, 1, 0)?;
  let projection = Projection::bind(&graph)?;
  let mut output = vec![0; samples.len()];
  measure(&projection, &mut output)?;
  let size = output.len();
  let rows = std::thread::scope(|scope| -> Result<_, String> {
    let (start, work) = sync_channel(0);
    let (send, done) = sync_channel(0);
    let peer = scope.spawn(move || -> Result<(), String> {
      let graph = Graph::open(b, model, 1, 1, 0)?;
      let projection = Projection::bind(&graph)?;
      let mut output = vec![0; size];
      measure(&projection, &mut output)?;
      while work.recv().is_ok() {
        let result = measure(&projection, &mut output)?;
        if send.send(result).is_err() {
          break;
        }
      }
      graph.close()
    });
    let mut rows = Vec::with_capacity(TIMED_ROUNDS);
    let result = (|| -> Result<(), String> {
      let begin = || start.send(()).map_err(|_| "Peer unavailable");
      let finish = || done.recv().map_err(|_| "Peer stopped");
      for _ in 0..TIMED_ROUNDS {
        let before_a = measure(&projection, &mut output)?;
        begin()?;
        let before_b = finish()?;
        begin()?;
        let concurrent_a = measure(&projection, &mut output)?;
        let concurrent_b = finish()?;
        let after_a = measure(&projection, &mut output)?;
        begin()?;
        let after_b = finish()?;
        let overlap = concurrent_a
          .1
          .min(concurrent_b.1)
          .checked_duration_since(concurrent_a.0.max(concurrent_b.0))
          .ok_or("No observed overlap")?;
        let times = [
          before_a,
          before_b,
          concurrent_a,
          concurrent_b,
          after_a,
          after_b,
        ];
        rows.push((times.map(|(begin, end)| end.duration_since(begin)), overlap));
      }
      Ok(())
    })();
    drop(start);
    drop(done);
    peer.join().map_err(|_| "Peer panicked")??;
    result?;
    Ok(rows)
  })?;
  graph.close()?;
  println!("round,calls,a_pre_us,b_pre_us,a_pair_us,b_pair_us,a_post_us,b_post_us,overlap_us");
  for (round, (times, overlap)) in rows.into_iter().enumerate() {
    print!("{},{SAMPLE_COUNT}", round + 1);
    for time in times.into_iter().chain([overlap]) {
      print!(",{:.3}", time.as_secs_f64() * 1e6);
    }
    println!();
  }
  Ok(())
}
