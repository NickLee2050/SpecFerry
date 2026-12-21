//! Untimed four-card capture and forced-input, single-card Decode replay.
//! Restore nonzero history before each collection. The four-layer output never
//! becomes the next input, which would change the computation being measured.
mod window;
use super::assets::RotaryTables;
use super::diagnostics::Snapshot;
use super::layers::{Decoder, LayerGraphs};
use super::package::{Package, VOCAB};
use super::stage::KvCommit;
use super::stage::Stage;
use super::{placement, Options, Result};
use specferry_rk1828::qwen4_inputs::HIDDEN_BYTES;
use specferry_rk1828::runtime::generation::Phase;
use specferry_rk1828::runtime::package::numbers;
use specferry_rk1828::runtime::tensor::{read_f32, read_words};
use specferry_rk1828::{finite_fp16, timing};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) const PROMPT: usize = 96;
pub(super) const OUTPUTS: usize = 16;
const START: usize = 4;
const END: usize = 7;
const STEPS: usize = OUTPUTS - 1;
const LAST: usize = PROMPT + STEPS - 1;

pub(super) fn write_tokens(root: &Path, prompt: &[u32], ids: &[u32]) -> Result<()> {
    if ids.len() != OUTPUTS {
        return Err("Generation ended before the last replay position".into());
    }
    let tokens: String = prompt
        .iter()
        .chain(&ids[..STEPS])
        .enumerate()
        .map(|(position, id)| format!("{position}\t{id}\n"))
        .collect();
    fs::write(root.join("positions.tsv"), tokens)?;
    Ok(())
}

pub(super) fn capture_layer(
    root: &Path,
    position: usize,
    index: usize,
    output: &[u8],
    layer: &Decoder<'_>,
) -> Result<()> {
    let row = Snapshot { root, position };
    if position >= PROMPT && (index + 1 == START || index == END) {
        row.bytes(&format!("layer-{index:02}-hidden.f16"), output)?;
    }
    if (START..=END).contains(&index) && [PROMPT - 1, PROMPT, LAST].contains(&position) {
        match layer {
            Decoder::Delta(delta) => row.delta(index, delta.snapshot()?)?,
            Decoder::Attention(attention) => {
                let (k, v) = attention.snapshot_prefix(position + 1)?;
                row.fp16("keys", &k)?;
                row.fp16("values", &v)?;
            }
        }
    }
    Ok(())
}

fn valid_positions(positions: &[u32], prompt: &[u32]) -> bool {
    prompt.len() == PROMPT
        && positions.len() == (LAST + 1) * 2
        && positions.chunks_exact(2).enumerate().all(|(i, row)| {
            row[0] as usize == i && row[1] < VOCAB && (i >= PROMPT || row[1] == prompt[i])
        })
}

struct State {
    delta: Vec<(Vec<f32>, Vec<f32>)>,
    kv: (Vec<u16>, Vec<u16>),
    occupied: usize,
}

impl State {
    fn read(root: &Path, position: usize) -> Result<Self> {
        let path = |name: &str| root.join(format!("pos-{position:03}-{name}"));
        let mut delta = Vec::new();
        for index in START..END {
            let field = |name| read_f32(&path(&format!("layer-{index:02}-{name}.f32")));
            let convolution = field("convolution")?;
            let recurrent = field("recurrent")?;
            if !convolution.iter().chain(&recurrent).all(|x| x.is_finite()) {
                return Err(format!("Nonfinite layer {index} state at {position}").into());
            }
            delta.push((convolution, recurrent));
        }
        let load = |name| -> Result<Vec<u16>> {
            let words = read_words(&path(name))?;
            if words.iter().any(|word| word & 0x7c00 == 0x7c00) {
                return Err(format!("Invalid attention {name} at {position}").into());
            }
            Ok(words)
        };
        Ok(Self {
            delta,
            kv: (load("keys.f16")?, load("values.f16")?),
            occupied: position + 1,
        })
    }

    fn restore(&self, layers: &mut [Decoder<'_>]) -> Result<()> {
        for (i, layer) in layers.iter_mut().enumerate() {
            match layer {
                Decoder::Delta(delta) => {
                    let (convolution, recurrent) = &self.delta[i];
                    delta.restore(convolution, recurrent)?;
                }
                Decoder::Attention(attention) => {
                    attention.restore_prefix(self.occupied, &self.kv.0, &self.kv.1)?;
                }
            }
        }
        Ok(())
    }

    fn check(&self, layers: &[Decoder<'_>]) -> Result<()> {
        for (i, layer) in layers.iter().enumerate() {
            let exact = match layer {
                Decoder::Delta(delta) => {
                    let (convolution, recurrent) = delta.snapshot()?;
                    let (expected_conv, expected_rec) = &self.delta[i];
                    let same = |left: &[f32], right: &[f32]| {
                        left.iter()
                            .map(|x| x.to_bits())
                            .eq(right.iter().map(|x| x.to_bits()))
                    };
                    same(&convolution, expected_conv) && same(&recurrent, expected_rec)
                }
                Decoder::Attention(attention) => {
                    attention.snapshot_prefix(self.occupied)? == self.kv
                }
            };
            if !exact {
                return Err(format!(
                    "Layer {} state differs after {} rows",
                    START + i,
                    self.occupied
                )
                .into());
            }
        }
        Ok(())
    }
}

struct Fixture {
    inputs: Vec<Vec<u8>>,
    outputs: Vec<Vec<u8>>,
    prefix: State,
    first: State,
    last: State,
}

impl Fixture {
    fn read(root: &Path, prompt: &[u32]) -> Result<Self> {
        let recorded = fs::read_to_string(root.join("positions.tsv"))?;
        let positions = numbers::<u32>(&recorded)?;
        if !valid_positions(&positions, prompt) {
            return Err("Block capture token positions do not match this request".into());
        }
        let rows = |index| -> Result<Vec<Vec<u8>>> {
            (PROMPT..=LAST)
                .map(|position| {
                    let file = format!("pos-{position:03}-layer-{index:02}-hidden.f16");
                    let row = fs::read(root.join(&file))?;
                    if row.len() != HIDDEN_BYTES || !finite_fp16(&row) {
                        return Err(format!("Invalid block row {file}").into());
                    }
                    Ok(row)
                })
                .collect()
        };
        Ok(Self {
            inputs: rows(START - 1)?,
            outputs: rows(END)?,
            prefix: State::read(root, PROMPT - 1)?,
            first: State::read(root, PROMPT)?,
            last: State::read(root, LAST)?,
        })
    }
}

fn run_collections(
    stage: &mut Stage<'_, '_, '_>,
    fixture: &Fixture,
    options: &Options<'_>,
) -> Result<()> {
    // Only one diagnostic pass enables the existing counters. Keep five clean
    // collections with ordinary requests immediately before and after tracing.
    for pass in 0..=6 {
        let warmup = pass == 0;
        let trace = pass == 3;
        fixture.prefix.restore(stage.layers)?;
        let mut rows = fixture.inputs.clone();
        let mut position_upload = Duration::ZERO;
        let mut commit_time = Duration::ZERO;
        let mut run = || -> Result<()> {
            for (offset, row) in rows.iter_mut().enumerate() {
                if options.prepare_attention {
                    // Replay has a single owner. Count preparation inside the
                    // measured step even though the real pipeline can hide it.
                    let start = trace.then(Instant::now);
                    stage.prepare_attention(PROMPT + offset)?;
                    if let Some(start) = start {
                        position_upload += start.elapsed();
                    }
                }
                if options.overlap_kv {
                    stage.run_row(
                        None,
                        PROMPT + offset,
                        row,
                        true,
                        KvCommit::AfterHandoff,
                        Phase::Decode,
                    )?;
                    let start = trace.then(Instant::now);
                    stage.commit_position(PROMPT + offset)?;
                    if let Some(start) = start {
                        commit_time += start.elapsed();
                    }
                } else {
                    stage.run_row(
                        None,
                        PROMPT + offset,
                        row,
                        false,
                        KvCommit::Inline,
                        Phase::Decode,
                    )?;
                }
                if warmup && offset == 0 {
                    fixture.first.check(stage.layers)?;
                }
            }
            Ok(())
        };
        let start = Instant::now();
        let totals = if trace {
            let (result, totals) = timing::measure(run);
            result?;
            Some(totals)
        } else {
            run()?;
            None
        };
        let elapsed = start.elapsed();
        for (i, (actual, expected)) in rows.iter().zip(&fixture.outputs).enumerate() {
            if actual != expected {
                return Err(
                    format!("Layer {END} output differs at position {}", PROMPT + i).into(),
                );
            }
        }
        fixture.last.check(stage.layers)?;
        if !warmup {
            println!(
                "pass={pass} steps={STEPS} trace={trace} wall_ms={:.6} ms_per_step={:.6} bitwise=true",
                elapsed.as_secs_f64() * 1000.0,
                elapsed.as_secs_f64() * 1000.0 / STEPS as f64
            );
        }
        if let Some(totals) = totals {
            if options.overlap_kv {
                println!("kv_commit_ms={:.6}", commit_time.as_secs_f64() * 1000.0);
            }
            if options.prepare_attention {
                println!(
                    "position_upload_ms={:.6}",
                    position_upload.as_secs_f64() * 1000.0
                );
            }
            let ports = totals.read.elapsed + totals.write.elapsed + totals.transfer.elapsed;
            println!(
                "graphs={} graph_ms={:.6} io_ms={:.6} delta_ms={:.6}",
                totals.graph.calls,
                totals.graph.elapsed.as_secs_f64() * 1000.0,
                ports.as_secs_f64() * 1000.0,
                totals.delta.elapsed.as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

pub(super) fn replay(
    directory: &Path,
    package: &Package<'_>,
    root: &Path,
    options: &Options<'_>,
) -> Result<()> {
    let fixture = Fixture::read(directory, &options.turns[0])?;
    let rotary = RotaryTables::read(&root.join("input-assets"), package.policy.capacity())?;
    if let Some(rows) = options.replay_window {
        return window::replay(rows, fixture, package, root, options, &rotary);
    }
    let plans = placement::plan(package, options.workers_per_card, options.core_groups())?;
    let cores = plans[0].cores.ok_or("Missing block core assignment")?;
    let graphs = (START..=END)
        .map(|index| LayerGraphs::load(&package.layers[index], root, cores[index]))
        .collect::<Result<Vec<_>>>()?;
    let result = (|| {
        let mut layers = graphs
            .iter()
            .map(|graph| graph.bind(package.policy.capacity(), None, options))
            .collect::<Result<Vec<_>>>()?;
        let mut next = vec![0; HIDDEN_BYTES];
        let mut stage = Stage {
            first: START,
            rotary: &rotary,
            delta_team: options.delta_team.as_ref(),
            layers: &mut layers,
            front: None,
            head: None,
            next: &mut next,
            snapshots: None,
            capture: None,
            adjacent_rows: false,
            card: None,
        };
        run_collections(&mut stage, &fixture, options)
    })();
    for graph in graphs.into_iter().rev() {
        graph.close()?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_covers_the_prompt_and_only_consumed_predictions() {
        let prompt = vec![5; PROMPT];
        let mut pairs: Vec<_> = (0..=LAST)
            .flat_map(|i| [i as u32, if i < PROMPT { 5 } else { 7 }])
            .collect();
        assert!(valid_positions(&pairs, &prompt));
        assert!(!valid_positions(&pairs[..2 * LAST], &prompt));
        pairs[2 * PROMPT] -= 1;
        assert!(!valid_positions(&pairs, &prompt));
        pairs[2 * PROMPT] += 1;
        pairs[2 * PROMPT - 1] += 1;
        assert!(!valid_positions(&pairs, &prompt));
    }
}
