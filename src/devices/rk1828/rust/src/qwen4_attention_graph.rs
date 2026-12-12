use crate::graph::{Fp16Tensor, Graph, Port, TensorLayout};
use crate::qwen4_attention::AttentionCache;
use std::ffi::OsString;
use std::time::{Duration, Instant};

pub const CAPACITY: u32 = 128;
pub const ATTENTION_BYTES: usize = 2048 * 2;
pub const ROTARY_BYTES: usize = 64 * 2;
const HEADS: u32 = 2;
const HEAD_WIDTH: u32 = 256;
const LANES: u32 = 16;
pub const STREAM_BYTES: usize = 8192 * 2;
const SCALES_BYTES: usize = 4 * 2;

const STRIPE: usize = (HEAD_WIDTH * LANES) as usize;
const PRESENT: usize = (HEADS * CAPACITY * HEAD_WIDTH) as usize;
const SCRATCH: usize = ((CAPACITY - 1) * HEAD_WIDTH) as usize;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvMode {
    #[default]
    Full,
    Ranged,
}

impl KvMode {
    pub fn parse(value: &OsString) -> Result<Self, String> {
        match value.to_str() {
            Some("full") => Ok(Self::Full),
            Some("ranged") => Ok(Self::Ranged),
            _ => Err("Unknown attention KV mode".into()),
        }
    }

    pub fn split_flag(arguments: &[OsString]) -> Result<(&[OsString], Self), String> {
        if let [rest @ .., option, mode] = arguments {
            if option == "--attention-kv" {
                return Ok((rest, Self::parse(mode)?));
            }
        }
        Ok((arguments, Self::Full))
    }
}

#[derive(Default)]
pub struct KvTransfer {
    pub elapsed: Duration,
    pub calls: usize,
    pub bytes: usize,
}

impl KvTransfer {
    fn record(&mut self, start: Instant, calls: usize, bytes: usize) {
        self.elapsed += start.elapsed();
        self.calls += calls;
        self.bytes += bytes;
    }
}

#[derive(Default)]
pub struct KvProfile {
    pub read: KvTransfer,
    pub write: KvTransfer,
    pub append: Duration,
}

enum AttentionInput<'a, 'graph> {
    Host(&'a [u8]),
    Device(&'a Port<'graph>),
}

/// Fixed-shape, causal C128 attention used at the short-context Qwen4 milestone.
pub struct AttentionStep<'graph> {
    graph: &'graph Graph,
    hidden: Port<'graph>,
    cos: Port<'graph>,
    sin: Port<'graph>,
    past_k: Fp16Tensor<'graph>,
    past_v: Fp16Tensor<'graph>,
    mask: Fp16Tensor<'graph>,
    attention: Port<'graph>,
    present_k: Fp16Tensor<'graph>,
    present_v: Fp16Tensor<'graph>,
    cache: AttentionCache,
    keys: Vec<u16>,
    values: Vec<u16>,
    mode: KvMode,
    initialized: bool,
    failed: bool,
    profile: Option<KvProfile>,
}

impl<'graph> AttentionStep<'graph> {
    pub fn new(graph: &'graph Graph) -> Result<Self, String> {
        Self::with_mode(graph, KvMode::Full)
    }

    pub fn with_mode(graph: &'graph Graph, mode: KvMode) -> Result<Self, String> {
        let past = [1, 1, CAPACITY - 1, HEAD_WIDTH, LANES];
        let present = [1, HEADS, CAPACITY, HEAD_WIDTH];
        Ok(Self {
            graph,
            hidden: graph.bind("hidden", false, ATTENTION_BYTES)?,
            cos: graph.bind("cos", false, ROTARY_BYTES)?,
            sin: graph.bind("sin", false, ROTARY_BYTES)?,
            past_k: graph.bind_fp16_tensor("past_k", false, TensorLayout::Nc1hwc2, &past)?,
            past_v: graph.bind_fp16_tensor("past_v", false, TensorLayout::Nc1hwc2, &past)?,
            mask: graph.bind_fp16_tensor(
                "mask",
                false,
                TensorLayout::Nc1hwc2,
                &[1, 1, 1, CAPACITY, LANES],
            )?,
            attention: graph.bind("attention", true, ATTENTION_BYTES)?,
            present_k: graph.bind_fp16_tensor("present_k", true, TensorLayout::Nchw, &present)?,
            present_v: graph.bind_fp16_tensor("present_v", true, TensorLayout::Nchw, &present)?,
            cache: AttentionCache::new(
                CAPACITY as usize,
                HEADS as usize,
                HEAD_WIDTH as usize,
                LANES as usize,
            )?,
            keys: vec![0; PRESENT],
            values: vec![0; PRESENT],
            mode,
            initialized: false,
            failed: false,
            profile: None,
        })
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        self.initialized = false;
        self.failed = false;
    }

    pub fn restore_prefix(
        &mut self,
        occupied: usize,
        keys: &[u16],
        values: &[u16],
    ) -> Result<(), String> {
        self.cache.restore_prefix(occupied, keys, values)?;
        self.initialized = false;
        self.failed = false;
        Ok(())
    }

    pub fn present(&self) -> (&[u16], &[u16]) {
        (&self.keys, &self.values)
    }

    pub fn next_inputs(&self) -> Result<(&[u16], &[u16], &[u16]), String> {
        self.cache.inputs()
    }

    pub fn initialize(&mut self) -> Result<(), String> {
        if self.failed {
            return Err("Attention cache must reset after a failed step".into());
        }
        if self.mode != KvMode::Full && !self.initialized {
            let (keys, values, _) = self.cache.inputs()?;
            self.failed = true;
            self.past_k.write(keys)?;
            self.past_v.write(values)?;
            self.failed = false;
            self.initialized = true;
        }
        Ok(())
    }

    fn read_present(&mut self) -> Result<(), String> {
        let start = self.profile.as_ref().map(|_| Instant::now());
        match self.mode {
            KvMode::Full => {
                self.present_k.read(&mut self.keys)?;
                self.present_v.read(&mut self.values)?;
                if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                    let bytes =
                        self.present_k.allocation_bytes() + self.present_v.allocation_bytes();
                    profile.read.record(start, 2, bytes);
                }
            }
            KvMode::Ranged => {
                for head in 0..HEADS as usize {
                    let first = SCRATCH + head * (CAPACITY * HEAD_WIDTH) as usize;
                    let range = first..first + HEAD_WIDTH as usize;
                    self.present_k
                        .read_range(first * 2, &mut self.keys[range.clone()])?;
                    self.present_v
                        .read_range(first * 2, &mut self.values[range])?;
                }
                if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                    profile
                        .read
                        .record(start, 4, (HEADS * HEAD_WIDTH * 4) as usize);
                }
            }
        }
        Ok(())
    }

    /// Return the synchronous core graph time, excluding transfers and cache append.
    pub fn run(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<Duration, String> {
        self.run_step(hidden, cos, sin, output, false)
    }

    pub fn run_capturing(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<Duration, String> {
        self.run_step(hidden, cos, sin, output, true)
    }

    fn run_step(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
        capture: bool,
    ) -> Result<Duration, String> {
        if output.len() != ATTENTION_BYTES {
            return Err("Unexpected Qwen4 attention output width".into());
        }
        self.execute(
            AttentionInput::Host(hidden),
            cos,
            sin,
            capture,
            |attention| attention.read_row(output),
        )
    }

    fn execute(
        &mut self,
        hidden: AttentionInput<'_, 'graph>,
        cos: &[u8],
        sin: &[u8],
        capture: bool,
        consume: impl FnOnce(&Port<'graph>) -> Result<(), String>,
    ) -> Result<Duration, String> {
        self.initialize()?;
        let position = self.cache.occupied();
        let (keys, values, mask) = self.cache.inputs()?;
        self.failed = true;
        if let AttentionInput::Host(bytes) = hidden {
            self.hidden.write_row(bytes)?;
        }
        self.cos.write_row(cos)?;
        self.sin.write_row(sin)?;
        if self.mode == KvMode::Full {
            let start = self.profile.as_ref().map(|_| Instant::now());
            self.past_k.write(keys)?;
            self.past_v.write(values)?;
            if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                let bytes = self.past_k.allocation_bytes() + self.past_v.allocation_bytes();
                profile.write.record(start, 2, bytes);
            }
        }
        self.mask.write(mask)?;

        let start = Instant::now();
        match hidden {
            AttentionInput::Host(_) => self.graph.run()?,
            AttentionInput::Device(port) => self.graph.run_with_rows([(port, &self.hidden)])?,
        }
        let elapsed = start.elapsed();

        self.read_present()?;
        // Consume the result before KV writes invalidate the core's outputs.
        consume(&self.attention)?;
        let start = self.profile.as_ref().map(|_| Instant::now());
        self.cache.append(&self.keys, &self.values)?;
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.append += start.elapsed();
        }
        // Finish all output reads before writes invalidate the graph's output readiness.
        // A diagnostic snapshot must not replace the data used for the actual append.
        if capture && self.mode == KvMode::Ranged {
            let scratch = |tensor: &[u16], head: usize| {
                let first = SCRATCH + head * (CAPACITY * HEAD_WIDTH) as usize;
                let mut row = [0; HEAD_WIDTH as usize];
                row.copy_from_slice(&tensor[first..first + HEAD_WIDTH as usize]);
                row
            };
            let keys = [scratch(&self.keys, 0), scratch(&self.keys, 1)];
            let values = [scratch(&self.values, 0), scratch(&self.values, 1)];
            self.present_k.read(&mut self.keys)?;
            self.present_v.read(&mut self.values)?;
            for head in 0..HEADS as usize {
                if keys[head] != scratch(&self.keys, head)
                    || values[head] != scratch(&self.values, head)
                {
                    return Err(format!(
                        "Attention KV range read differs at position {position}, head {head}"
                    ));
                }
            }
        }
        if self.mode != KvMode::Full && position < CAPACITY as usize - 1 {
            let (keys, values, _) = self.cache.inputs()?;
            let first = position * STRIPE;
            let range = first..first + STRIPE;
            let start = self.profile.as_ref().map(|_| Instant::now());
            self.past_k.write_range(first * 2, &keys[range.clone()])?;
            self.past_v.write_range(first * 2, &values[range])?;
            if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                profile.write.record(start, 2, STRIPE * 4);
            }
        }
        self.failed = false;
        Ok(elapsed)
    }
}

/// Attention hyper-connection, causal attention, and the residual/MoE suffix.
pub struct AttentionLayer<'graph> {
    pre: &'graph Graph,
    post: &'graph Graph,
    pre_hidden: Port<'graph>,
    mixed: Port<'graph>,
    pre_scales: Port<'graph>,
    post_attention: Port<'graph>,
    post_hidden: Port<'graph>,
    post_scales: Port<'graph>,
    output: Port<'graph>,
    step: AttentionStep<'graph>,
    device_rows: bool,
    mixed_bytes: Vec<u8>,
    attention_bytes: Vec<u8>,
    failed: bool,
}

impl<'graph> AttentionLayer<'graph> {
    pub fn new(
        pre: &'graph Graph,
        core: &'graph Graph,
        post: &'graph Graph,
    ) -> Result<Self, String> {
        Self::with_mode(pre, core, post, KvMode::Full)
    }

    pub fn with_mode(
        pre: &'graph Graph,
        core: &'graph Graph,
        post: &'graph Graph,
        mode: KvMode,
    ) -> Result<Self, String> {
        Ok(Self {
            pre,
            post,
            pre_hidden: pre.bind("hidden", false, STREAM_BYTES)?,
            mixed: pre.bind("input", true, ATTENTION_BYTES)?,
            pre_scales: pre.bind("attn_scales", true, SCALES_BYTES)?,
            post_attention: post.bind("attention", false, ATTENTION_BYTES)?,
            post_hidden: post.bind("hidden", false, STREAM_BYTES)?,
            post_scales: post.bind("attn_scales", false, SCALES_BYTES)?,
            output: post.bind("output", true, STREAM_BYTES)?,
            step: AttentionStep::with_mode(core, mode)?,
            device_rows: false,
            mixed_bytes: vec![0; ATTENTION_BYTES],
            attention_bytes: vec![0; ATTENTION_BYTES],
            failed: false,
        })
    }

    pub fn with_device_rows(mut self, enabled: bool) -> Self {
        self.device_rows = enabled;
        self
    }

    pub fn reset(&mut self) {
        self.step.reset();
        self.failed = false;
    }

    pub fn initialize_kv(&mut self) -> Result<(), String> {
        self.step.initialize()
    }

    pub fn enable_kv_profile(&mut self) {
        self.step.profile = Some(KvProfile::default());
    }

    pub fn kv_profile(&self) -> Option<&KvProfile> {
        self.step.profile.as_ref()
    }

    pub fn run(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<(), String> {
        self.run_step(hidden, cos, sin, output, false)
    }

    /// Read the device's full present K/V before publishing the new input stripe.
    /// Use in a separate correctness run, as these extra reads perturb timings.
    pub fn run_capturing(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<&AttentionStep<'graph>, String> {
        self.run_step(hidden, cos, sin, output, true)?;
        Ok(&self.step)
    }

    fn run_step(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
        capture: bool,
    ) -> Result<(), String> {
        if self.failed {
            return Err("Qwen4 attention layer must reset after a failed step".into());
        }
        if hidden.len() != STREAM_BYTES || output.len() != STREAM_BYTES {
            return Err("Unexpected Qwen4 hyper-connection row size".into());
        }
        self.failed = true;
        if self.device_rows {
            self.pre
                .run_with_shared_input(&self.post_hidden, &self.pre_hidden, hidden)?;
            self.step.execute(
                AttentionInput::Device(&self.mixed),
                cos,
                sin,
                capture,
                |attention| {
                    self.post.run_with_rows([
                        (attention, &self.post_attention),
                        (&self.pre_scales, &self.post_scales),
                    ])
                },
            )?;
        } else {
            self.pre_hidden.write_row(hidden)?;
            self.pre.run()?;
            self.mixed.read_row(&mut self.mixed_bytes)?;
            self.step.run_step(
                &self.mixed_bytes,
                cos,
                sin,
                &mut self.attention_bytes,
                capture,
            )?;
            self.post_attention.write_row(&self.attention_bytes)?;
            self.post_hidden.write_row(hidden)?;
            self.pre_scales.transfer_to(&self.post_scales)?;
            self.post.run()?;
        }
        self.output.read_row(output)?;
        self.failed = false;
        Ok(())
    }
}
