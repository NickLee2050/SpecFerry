//! A boundary lives only inside one diagnostic call on one loaded serial engine.
use super::super::stage::PleSchedule;
use super::{Batch, Decoder, Engine, Request, Result};
use specferry_rk1828::runtime::generation::Phase;
use std::time::Instant;

enum LayerState {
  Delta(Vec<f32>, Vec<f32>),
  Attention(Vec<u16>, Vec<u16>),
}

struct Boundary {
  ple: Vec<u16>,
  states: Vec<LayerState>,
}

fn capture(request: &Request, position: usize) -> Result<Boundary> {
  let PleSchedule::Inline(ple) = &request.front.ple else {
    return Err("Restore requires inline PLE".into());
  };
  let mut states = Vec::new();
  for layer in &request.layers {
    states.push(match layer {
      Decoder::Delta(delta) => {
        let (taps, state) = delta.snapshot()?;
        LayerState::Delta(taps, state)
      }
      Decoder::Attention(attention) => {
        let (keys, values) = attention.snapshot_prefix(position)?;
        LayerState::Attention(keys, values)
      }
    });
  }
  Ok(Boundary {
    ple: ple.snapshot()?,
    states,
  })
}

fn restore(request: &mut Request, saved: &Boundary, prompt: &[u32]) -> Result<()> {
  request.reset()?;
  // Rebuild the rolling n-gram history without running the decoder.
  for &id in prompt {
    request
      .front
      .encoder
      .write(id, &mut request.hidden, &mut request.front.ngram)?;
  }
  let PleSchedule::Inline(ple) = &mut request.front.ple else {
    return Err("Restore requires inline PLE".into());
  };
  ple.restore(&saved.ple)?;
  for (layer, state) in request.layers.iter_mut().zip(&saved.states) {
    match (layer, state) {
      (Decoder::Delta(d), LayerState::Delta(taps, recurrent)) => d.restore(taps, recurrent)?,
      (Decoder::Attention(a), LayerState::Attention(k, v)) => {
        a.restore_prefix(prompt.len(), k, v)?
      }
      _ => return Err("Incompatible layer state".into()),
    }
  }
  Ok(())
}

fn compare(a: &Boundary, b: &Boundary) -> Result<()> {
  if a.ple != b.ple || a.states.len() != b.states.len() {
    return Err("PLE or decoder count changed".into());
  }
  let exact = |x: &[f32], y: &[f32]| {
    x.iter()
      .map(|v| v.to_bits())
      .eq(y.iter().map(|v| v.to_bits()))
  };
  for (index, pair) in a.states.iter().zip(&b.states).enumerate() {
    let same = match pair {
      (LayerState::Delta(t, r), LayerState::Delta(u, s)) => exact(t, u) && exact(r, s),
      (LayerState::Attention(k, v), LayerState::Attention(l, w)) => k == l && v == w,
      _ => false,
    };
    if !same {
      return Err(format!("State mismatch at layer {index}").into());
    }
  }
  Ok(())
}

fn advance(request: &mut Request, position: usize, ids: &[u32]) -> Result<u32> {
  let batch = Batch {
    position,
    rows: ids.len(),
    last: true,
    trace: false,
    queued: None,
    phase: if position == 0 {
      Phase::Prefill
    } else {
      Phase::Decode
    },
  };
  request
    .forward(ids, batch)?
    .ok_or_else(|| "No prediction".into())
}

pub(super) fn verify(request: &mut Request, prompt: &[u32], inputs: &[u32]) -> Result<()> {
  request.reset()?;
  let start = Instant::now();
  let first = advance(request, 0, prompt)?;
  let prefill = start.elapsed();
  if first != inputs[0] {
    return Err("First prediction differs from supplied continuation".into());
  }
  let start = Instant::now();
  let saved = capture(request, prompt.len())?;
  let capture_time = start.elapsed();
  let payload = saved.ple.len() * 2
    + saved
      .states
      .iter()
      .map(|s| match s {
        LayerState::Delta(t, r) => (t.len() + r.len()) * 4,
        LayerState::Attention(k, v) => (k.len() + v.len()) * 2,
      })
      .sum::<usize>();
  // Bound memory to three snapshots. Compare a fresh and restored prefix at every step.
  let mut times = Vec::new();
  for end in 1..=inputs.len() {
    request.reset()?;
    if advance(request, 0, prompt)? != first {
      return Err("Fresh Prefill changed prediction".into());
    }
    compare(&saved, &capture(request, prompt.len())?)?;
    let run = |request: &mut Request| -> Result<Vec<u32>> {
      inputs[..end]
        .iter()
        .enumerate()
        .map(|(i, id)| advance(request, prompt.len() + i, std::slice::from_ref(id)))
        .collect()
    };
    let expected = run(request)?;
    let control = capture(request, prompt.len() + end)?;
    let start = Instant::now();
    restore(request, &saved, prompt)?;
    times.push(start.elapsed().as_secs_f64());
    // PLE restore writes the input buffer. Its output can only be read after a step.
    if run(request)? != expected {
      return Err("Predictions changed after restore".into());
    }
    compare(&control, &capture(request, prompt.len() + end)?)?;
  }
  request.reset()?;
  println!(
    "diagnostic=restore steps={} position={} first_id={first} state_bytes={payload} state=exact",
    inputs.len(),
    prompt.len()
  );
  println!(
    "prefill_s={:.6} capture_s={:.6} restore_s={times:?}",
    prefill.as_secs_f64(),
    capture_time.as_secs_f64()
  );
  Ok(())
}
