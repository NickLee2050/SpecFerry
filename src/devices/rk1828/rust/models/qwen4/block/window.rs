//! Replay a real four-layer C512 window. Only the external input rows are forced.
//! The prefix, KV and convolution and recurrent states are rebuilt on each pass.
use super::super::package::LayerSpec;
use super::super::stage::reset_layers;
use super::{
    finite_fp16, placement, Decoder, Fixture, KvCommit, Options, Package, Result, RotaryTables,
    State, END, HIDDEN_BYTES, LAST, PROMPT, START, STEPS,
};
use specferry_rk1828::qwen4_attention_graph::AttentionLayer;
use specferry_rk1828::qwen4_delta_layer::DeltaLayer;
use specferry_rk1828::runtime::package::{asset, open_with_capacity};
use specferry_rk1828::runtime::tensor::read_f32;
use specferry_rk1828::timing;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

const CAPACITY: usize = 512;
const HEAD_WIDTH: usize = 256;
const HEADS: usize = 2;
const RESIDUAL_CAPACITY: usize = 256 * 1024;

// The C128 capture has 127 past positions per head. The empty portion must
// be padding. Reinterpretation as a contiguous C512 buffer would move head 1.
fn extend_history(state: &mut State) -> Result<()> {
    for values in [&mut state.kv.0, &mut state.kv.1] {
        let stride = values.len() / HEADS;
        let live = state.occupied * HEAD_WIDTH;
        let target = (CAPACITY - 1) * HEAD_WIDTH;
        if values.len() != HEADS * stride
            || ![127 * HEAD_WIDTH, target].contains(&stride)
            || live > stride
        {
            return Err("Invalid archived KV dimensions".into());
        }
        let mut extended = vec![0; HEADS * target];
        for (src, dst) in values
            .chunks_exact(stride)
            .zip(extended.chunks_exact_mut(target))
        {
            if src[live..].iter().any(|&word| word != 0) {
                return Err("Unexpected KV beyond the captured prefix".into());
            }
            dst[..live].copy_from_slice(&src[..live]);
        }
        *values = extended;
    }
    Ok(())
}

struct Window {
    fixture: Fixture,
    inputs: Vec<u8>,
    expected: Vec<u8>,
}

impl Window {
    fn read(directory: &Path, mut fixture: Fixture) -> Result<Self> {
        let read = |name: &str| -> Result<Vec<u8>> {
            let data = fs::read(directory.join(name))?;
            if data.len() != (LAST + 1) * HIDDEN_BYTES || !finite_fp16(&data) {
                return Err(format!("Expected 111 finite hidden rows in {name}").into());
            }
            Ok(data)
        };
        let inputs = read("layer-03.f16")?;
        let expected = read("layer-07.f16")?;
        for (rows, archive) in [(&inputs, &fixture.inputs), (&expected, &fixture.outputs)] {
            if !rows[PROMPT * HIDDEN_BYTES..]
                .chunks_exact(HIDDEN_BYTES)
                .eq(archive.iter().map(Vec::as_slice))
            {
                return Err("Window and original Decode capture differ".into());
            }
        }
        for state in [&mut fixture.prefix, &mut fixture.first, &mut fixture.last] {
            extend_history(state)?;
        }
        Ok(Self {
            fixture,
            inputs,
            expected,
        })
    }

    fn run(
        &self,
        layers: &mut [Decoder<'_>],
        rotary: &RotaryTables,
        options: &Options<'_>,
    ) -> Result<()> {
        for pass in 0..=6 {
            let trace = pass == 3;
            let mut rows = self.inputs.clone();
            reset_layers(START, layers)?;
            for decode in [false, true] {
                let (begin, end) = if decode {
                    (PROMPT, LAST + 1)
                } else {
                    (0, PROMPT)
                };
                let mut elapsed = Duration::ZERO;
                let mut first = Duration::ZERO;
                let mut collect = || -> Result<()> {
                    for position in begin..end {
                        let start = Instant::now();
                        let row = &mut rows[position * HIDDEN_BYTES..(position + 1) * HIDDEN_BYTES];
                        let [Decoder::Delta(a), Decoder::Delta(b), Decoder::Delta(c), Decoder::Attention(d)] =
                            layers
                        else {
                            return Err(
                                "Expected three DeltaNet layers followed by attention".into()
                            );
                        };
                        let team = if decode {
                            options.delta_team.as_ref()
                        } else {
                            None
                        };
                        b.run_after_delta(a, row, team)?;
                        let (cos, sin) = rotary.row(position);
                        let commit = if decode {
                            d.prepare_position(position, cos, sin)?;
                            KvCommit::AfterHandoff
                        } else {
                            KvCommit::Inline
                        };
                        d.run_after_delta(c, team, position, row, (cos, sin), commit, false)?;
                        if decode {
                            d.commit_position(position, false)?;
                        }
                        let duration = start.elapsed();
                        elapsed += duration;
                        if position == PROMPT {
                            first = duration;
                            self.fixture.first.check(layers)?;
                        }
                    }
                    Ok(())
                };
                let phase = if decode { "decode" } else { "prefill" };
                if trace {
                    let (status, totals) = timing::measure(collect);
                    status?;
                    let io = totals.read.elapsed + totals.write.elapsed + totals.transfer.elapsed;
                    println!(
                        "phase={phase} graphs={} graph_ms={:.4} io_ms={:.4} cpu_ms={:.4}",
                        totals.graph.calls,
                        ms(totals.graph.elapsed),
                        ms(io),
                        ms(totals.delta.elapsed)
                    );
                } else {
                    collect()?;
                }
                if decode {
                    self.fixture.last.check(layers)?;
                } else {
                    self.fixture.prefix.check(layers)?;
                }
                for p in begin..end {
                    let range = p * HIDDEN_BYTES..(p + 1) * HIDDEN_BYTES;
                    if rows[range.clone()] != self.expected[range] {
                        return Err(format!("Layer {END} differs at position {p}").into());
                    }
                }
                if pass > 0 {
                    let count = if decode { STEPS } else { PROMPT };
                    println!("phase={phase} pass={pass} trace={trace} rows={count} elapsed_ms={:.6} ms_per_row={:.6} first_decode_ms={:.6} bitwise=true",
                        ms(elapsed),ms(elapsed)/count as f64,ms(first));
                }
            }
        }
        Ok(())
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

struct Binding<'a> {
    root: &'a Path,
    name: &'a str,
    inputs: u32,
    outputs: u32,
    reserve: usize,
    core: u32,
}

impl<'a> Binding<'a> {
    fn new(root: &'a Path, name: &'a str, ports: (u32, u32), core: u32) -> Self {
        Self {
            root,
            name,
            inputs: ports.0,
            outputs: ports.1,
            core,
            reserve: 0,
        }
    }

    fn with_residual(mut self) -> Self {
        self.reserve = RESIDUAL_CAPACITY;
        self
    }

    fn size(&self) -> Result<u64> {
        let path = asset(self.root, self.name)?;
        let mut size = 0u64;
        for file in ["model.rknn", "model.weight"] {
            let metadata = fs::metadata(path.join(file))?;
            if !metadata.is_file() || metadata.len() == 0 {
                return Err("Missing graph payload".into());
            }
            size = size
                .checked_add(metadata.len())
                .ok_or("Invalid graph payload size")?;
        }
        Ok(size)
    }
}

pub(super) fn replay(
    directory: &Path,
    fixture: Fixture,
    package: &Package<'_>,
    root: &Path,
    options: &Options<'_>,
    rotary: &RotaryTables,
) -> Result<()> {
    let window = Window::read(directory, fixture)?;
    let plans = placement::paired_plan(package)?;
    let layers = &package.layers[START..=END];
    let card = layers[0].card();
    if layers.iter().any(|layer| layer.card() != card)
        || !plans[2].adjacent_rows()
        || !plans[3].adjacent_rows()
    {
        return Err("Window requires two adjacent pairs on one card".into());
    }
    let left = plans[2].cores.ok_or("Missing first core")?[START];
    let right = plans[3].cores.ok_or("Missing second core")?[END];
    let [LayerSpec::Delta {
        pre: p4,
        post: s4,
        host: w4,
        ..
    }, LayerSpec::Delta {
        pre: p5,
        post: s5,
        host: w5,
        ..
    }, LayerSpec::Delta {
        pre: p6,
        post: s6,
        host: w6,
        ..
    }, LayerSpec::Attention {
        pre: p7,
        core: a7,
        post: s7,
        ..
    }] = layers
    else {
        return Err("Unexpected Qwen4 block topology".into());
    };
    let host = [w4, w5, w6].map(|name| asset(root, name));
    let mut weights = Vec::new();
    // Include both model files, three state-weight vectors and headroom for
    // the rotary tables before opening any device graph.
    let mut bytes = 1u64 << 20;
    for path in host {
        let path = path?;
        bytes = bytes
            .checked_add(fs::metadata(&path)?.len())
            .ok_or("Invalid weight size")?;
        if bytes > 1 << 30 {
            return Err("Oversized host weights".into());
        }
        weights.push(read_f32(&path)?);
    }
    let mut specs = vec![Binding::new(root, p4, (1, 2), left)];
    if let Some(patch) = options.joined_graphs {
        specs.push(Binding::new(patch, "post4-pre5", (3, 3), left).with_residual());
    } else {
        specs.push(Binding::new(root, s4, (3, 1), left).with_residual());
        specs.push(Binding::new(root, p5, (1, 2), left));
    }
    let (attention, name) = options
        .joined_graphs
        .map_or((root, *a7), |p| (p, "current-kv"));
    specs.extend([
        Binding::new(root, s5, (3, 1), left),
        Binding::new(root, p6, (1, 2), right),
        Binding::new(root, s6, (3, 1), right),
        Binding::new(root, p7, (1, 2), right),
        Binding::new(attention, name, (6, 3), right),
        Binding::new(root, s7, (3, 1), right),
    ]);
    for spec in &specs {
        bytes = bytes
            .checked_add(spec.size()?)
            .ok_or("Invalid constant payload size")?;
        if bytes > 1 << 30 {
            return Err("Replay constants exceed 1 GiB".into());
        }
    }
    let mut graphs = Vec::new();
    for s in specs {
        graphs.push(open_with_capacity(
            s.root, s.name, card, s.inputs, s.outputs, s.core, s.reserve,
        )?);
    }
    let result = (|| -> Result<()> {
        let (first, last) = graphs.split_at(graphs.len() - 5);
        let [pre6, post6, pre7, core7, post7] = last else {
            return Err("Missing second pair".into());
        };
        let ([layer4, layer5], attention7) = match first {
            [pre4, middle, post5] => (
                DeltaLayer::joined_pair(pre4, middle, post5, [&weights[0], &weights[1]])?,
                AttentionLayer::with_current_row(pre7, core7, post7)?,
            ),
            [pre4, post4, pre5, post5] => {
                let mut layer4 = DeltaLayer::new(pre4, post4, &weights[0])?.with_device_rows(true);
                layer4.enable_ranged_hidden()?;
                (
                    [
                        layer4,
                        DeltaLayer::new(pre5, post5, &weights[1])?.with_device_rows(true),
                    ],
                    AttentionLayer::with_context(pre7, core7, post7, options.kv, CAPACITY)?,
                )
            }
            _ => return Err("Unexpected first pair".into()),
        };
        let mut layer6 = DeltaLayer::new(pre6, post6, &weights[2])?.with_device_rows(true);
        layer6.enable_ranged_hidden()?;
        let mut decoders = [
            Decoder::Delta(layer4),
            Decoder::Delta(layer5),
            Decoder::Delta(layer6),
            Decoder::Attention(attention7.with_device_rows(true)),
        ];
        window.run(&mut decoders, rotary, options)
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
    fn kv_extension_keeps_both_head_offsets_and_rejects_extra_history() {
        let mut state = State {
            occupied: 96,
            delta: vec![],
            kv: (vec![0; 2 * 127 * 256], vec![0; 2 * 127 * 256]),
        };
        state.kv.0[0] = 7;
        state.kv.0[127 * 256] = 9;
        state.kv.1[96 * 256] = 1;
        assert!(extend_history(&mut state).is_err());
        state.kv.1[96 * 256] = 0;
        extend_history(&mut state).unwrap();
        assert_eq!(state.kv.0[0], 7);
        assert_eq!(state.kv.0[511 * 256], 9);
        assert_eq!(state.kv.0[127 * 256], 0);
    }
}
