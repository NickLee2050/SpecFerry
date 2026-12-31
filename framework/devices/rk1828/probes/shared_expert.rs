//! Compare one W8 shared expert across input shapes, cores and handoff modes.
//! This replay repeats 16 real rows. It never performs routing or generation.
use specferry_rk1828::graph::{Graph, TensorLayout};
use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

const WIDTH: usize = 2048;
const INNER: usize = 512;
const SAMPLES: usize = 16;

pub(super) fn run(
  device: &OsStr,
  case: &OsStr,
  samples: &OsStr,
  output: &OsStr,
) -> Result<(), Box<dyn Error>> {
  let dir = Path::new(case);
  let id = dir
    .file_name()
    .and_then(OsStr::to_str)
    .ok_or("Missing case")?;
  let fields = id.split('-').collect::<Vec<_>>();
  let [kind, batch, rows, cores] = fields.as_slice() else {
    return Err("Expected PART-BATCH-ROWS-CORES".into());
  };
  let (b, m, c) = (
    batch.parse::<u32>()?,
    rows.parse::<u32>()?,
    cores.parse::<u32>()?,
  );
  let split = match (*kind, b, m, c) {
    ("expand", 1, 1 | 128, 1) => true,
    ("joined", 1, 16 | 32 | 64, 1) => false,
    ("joined", 1, 1 | 128, 1 | 2 | 4 | 8)
    | ("joined", 4, 32, 1 | 2 | 4 | 8)
    | ("joined", 1, 127, 1) => false,
    _ => return Err("Unsupported expert replay".into()),
  };
  let bytes = fs::read(samples)?;
  if bytes.len() != SAMPLES * WIDTH * 2 {
    return Err("Expected 16 FP16 rows".into());
  }
  let values = bytes
    .chunks_exact(2)
    .map(|x| u16::from_le_bytes([x[0], x[1]]));
  if matches!(m, 16 | 32 | 64) && b == 1 {
    let input = values.cycle().take(128 * WIDTH).collect::<Vec<_>>();
    return Ok(shard_rows(device, dir, m, &input, Path::new(output))?);
  }
  let count = (b * m) as usize;
  let input = values
    .cycle()
    .take(count.max(SAMPLES) * WIDTH)
    .collect::<Vec<_>>();
  let out = Path::new(output);
  fs::create_dir(out)?;
  let producer = Graph::open(device, dir, 1, 1, 0)?;
  let consumer = if split {
    Some(Graph::open(
      device,
      &dir.with_file_name(format!("down-1-{m}-1")),
      1,
      1,
      0,
    )?)
  } else {
    None
  };
  if producer.core_mask() != (1 << c) - 1 || consumer.as_ref().is_some_and(|g| g.core_mask() != 1) {
    return Err("Unexpected core mask".into());
  }
  let shape = [b, m, WIDTH as u32];
  let middle = [b, m, INNER as u32];
  let layout = || TensorLayout::Undefined;
  let src = producer.bind_fp16_tensor("hidden", false, layout(), &shape)?;
  let dst =
    consumer
      .as_ref()
      .unwrap_or(&producer)
      .bind_fp16_tensor("output", true, layout(), &shape)?;
  let relay = match &consumer {
    Some(g) => Some((
      producer.bind_fp16_tensor("mixed", true, layout(), &middle)?,
      g.bind_fp16_tensor("mixed", false, layout(), &middle)?,
    )),
    None => None,
  };
  let mut mid = vec![0; count * INNER];
  let mut result = vec![0; count * WIDTH];
  let mut log = Vec::new();
  let modes: &[&str] = if split {
    &["host", "reuse"]
  } else if (b, m, c) == (1, 128, 1) {
    &["joined", "padded"]
  } else {
    &["joined"]
  };
  let mut padded = vec![0; input.len()];
  // Reverse the paired order each round. Exclude warmup, validation and logging.
  let mut snapshots = vec![Vec::new(); modes.len()];
  for round in 0..=SAMPLES {
    let row = if count == 1 {
      round.saturating_sub(1)
    } else {
      0
    };
    for i in 0..modes.len() {
      let k = if round % 2 == 0 {
        i
      } else {
        modes.len() - 1 - i
      };
      let mode = modes[k];
      let start = Instant::now();
      let values = if mode == "padded" {
        padded[..127 * WIDTH].copy_from_slice(&input[..127 * WIDTH]);
        padded[127 * WIDTH..].fill(0);
        &padded
      } else {
        &input
      };
      src.write(&values[row * WIDTH..(row + count) * WIDTH])?;
      let a = Instant::now();
      producer.run()?;
      let b = Instant::now();
      let mut handoff = b;
      if let (Some(g), Some((from, to))) = (&consumer, &relay) {
        if mode == "host" {
          from.read(&mut mid)?;
          to.write(&mid)?;
          handoff = Instant::now();
          g.run()?;
        } else {
          g.run_with_tensor(from, to)?;
        }
      }
      let end = Instant::now();
      dst.read(&mut result)?;
      let wall = start.elapsed();
      if round == 0 {
        continue;
      }
      let graph = (b - a) + (end - handoff);
      log.push((
        mode,
        round,
        graph.as_nanos(),
        (handoff - b).as_nanos(),
        wall.as_nanos(),
      ));
      let actual = if mode == "padded" { 127 } else { count };
      let sample = &result[..actual * WIDTH];
      if count == 1 || round == 1 {
        snapshots[k].extend_from_slice(sample);
      } else if snapshots[k] != sample {
        println!("unstable mode={mode} round={round}");
      }
    }
  }
  if let Some(g) = consumer {
    g.close()?;
  }
  producer.close()?;
  for (name, data) in modes.iter().zip(snapshots) {
    let bytes = data
      .into_iter()
      .flat_map(u16::to_le_bytes)
      .collect::<Vec<_>>();
    fs::write(out.join(format!("{name}.f16")), bytes)?;
  }
  println!("mode,round,graph_ns,host_relay_ns,wall_ns");
  for (mode, round, graph, relay, wall) in log {
    println!("{mode},{round},{graph},{relay},{wall}");
  }
  Ok(())
}

// One worker owns each single-core graph. Disjoint rows require no reduction.
// Time a device-only dispatch separately to exclude overlapping host transfers.
fn shard_rows(
  device: &OsStr,
  dir: &Path,
  rows: u32,
  input: &[u16],
  out: &Path,
) -> Result<(), String> {
  let mut result = vec![0; input.len()];
  let mut samples = Vec::new();
  thread::scope(|scope| -> Result<(), String> {
    let mut workers = Vec::new();
    let size = rows as usize * WIDTH;
    for (index, (x, y)) in input
      .chunks_exact(size)
      .zip(result.chunks_exact_mut(size))
      .enumerate()
    {
      let (request, events) = mpsc::channel();
      let (done, reply) = mpsc::channel();
      let worker = scope.spawn(move || -> Result<(), String> {
        let core = index as u32;
        let g = Graph::open(device, dir, 1, 1, core)?;
        if g.core_mask() != 1 << core {
          return Err("Unexpected worker placement".into());
        }
        let shape = [1, rows, WIDTH as u32];
        let src = g.bind_fp16_tensor("hidden", false, TensorLayout::Undefined, &shape)?;
        let dst = g.bind_fp16_tensor("output", true, TensorLayout::Undefined, &shape)?;
        // Serialize model loading. Only the timed work should compete for the device.
        done
          .send(std::time::Duration::ZERO)
          .map_err(|e| e.to_string())?;
        let mut baseline = Vec::new();
        let mut changed = false;
        while let Ok(full) = events.recv() {
          if full {
            src.write(x)?;
          }
          let start = Instant::now();
          g.run()?;
          let duration = start.elapsed();
          if full {
            dst.read(y)?;
          }
          if done.send(duration).is_err() {
            break;
          }
          if full {
            if baseline.is_empty() {
              baseline.extend_from_slice(y);
            } else {
              changed |= baseline != y;
            }
          }
        }
        if changed {
          println!("unstable mode=sharded core={index}");
        }
        g.close()
      });
      if reply.recv().is_err() {
        return worker.join().map_err(|_| "Worker panicked")?;
      }
      workers.push((request, reply, worker));
    }
    let dispatch = |full| -> Result<_, String> {
      let start = Instant::now();
      for (tx, _, _) in &workers {
        tx.send(full).map_err(|_| "Worker stopped")?;
      }
      let mut fastest = std::time::Duration::MAX;
      let mut slowest = std::time::Duration::ZERO;
      for (_, rx, _) in &workers {
        let t = rx.recv().map_err(|_| "Worker failed")?;
        fastest = fastest.min(t);
        slowest = slowest.max(t);
      }
      Ok((start.elapsed(), fastest, slowest))
    };
    // No barrier waits on a failed peer. Close every channel even on early failure.
    let status = (|| -> Result<(), String> {
      dispatch(true)?;
      for _ in 0..SAMPLES {
        let (graph, fast, slow) = dispatch(false)?;
        let (wall, _, _) = dispatch(true)?;
        samples.push((graph, wall, fast, slow));
      }
      Ok(())
    })();
    let mut failures = Vec::new();
    for (tx, _, worker) in workers {
      drop(tx);
      if let Err(e) = worker.join().map_err(|_| "Worker panicked")? {
        failures.push(e);
      }
    }
    if failures.is_empty() {
      status
    } else {
      Err(failures.join(", "))
    }
  })?;
  fs::create_dir(out).map_err(|e| e.to_string())?;
  let data = result
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .collect::<Vec<_>>();
  fs::write(out.join("sharded.f16"), data).map_err(|e| e.to_string())?;
  println!("mode,round,graph_ns,host_relay_ns,wall_ns,fastest_ns,slowest_ns");
  for (i, (graph, wall, fast, slow)) in samples.into_iter().enumerate() {
    println!(
      "sharded,{},{},0,{},{},{}",
      i + 1,
      graph.as_nanos(),
      wall.as_nanos(),
      fast.as_nanos(),
      slow.as_nanos()
    );
  }
  Ok(())
}
