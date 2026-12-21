use crate::graph::{Fp16Tensor, Graph, Port, TensorLayout};
use crate::qwen4_delta::DeltaTeam;
use crate::qwen4_delta_layer::DeltaLayer;
use crate::runtime::kv::AttentionCache;
use std::ffi::OsString;
use std::time::{Duration, Instant};

/// Default for legacy C128 packages and existing callers.
pub const CAPACITY: u32 = 128;

/// Select a compiled shape before allocating any graph-specific buffers.
/// The packaged RoPE rows and every bound attention port must agree with it.
pub fn validate_capacity(capacity: usize) -> Result<(), String> {
    match capacity {
        128 | 512 | 1024 | 2048 => Ok(()),
        _ => Err(format!(
            "Unsupported Qwen4 graph capacity {capacity}, expected C128, C512, C1024 or C2048"
        )),
    }
}
pub const ATTENTION_BYTES: usize = 2048 * 2;
pub const ROTARY_BYTES: usize = 64 * 2;
const HEADS: u32 = 2;
const HEAD_WIDTH: u32 = 256;
const LANES: u32 = 16;
pub const STREAM_BYTES: usize = 8192 * 2;
const SCALES_BYTES: usize = 4 * 2;

const STRIPE: usize = (HEAD_WIDTH * LANES) as usize;

// Only the worker that owns the graph may write the position inputs.
// Save the small rotary rows so an unrelated request can never consume them.
#[derive(PartialEq, Eq)]
struct PreparedPosition {
    position: usize,
    cos: [u8; ROTARY_BYTES],
    sin: [u8; ROTARY_BYTES],
}

impl PreparedPosition {
    fn new(position: usize, cos: &[u8], sin: &[u8]) -> Result<Self, String> {
        Ok(Self {
            position,
            cos: cos.try_into().map_err(|_| "Invalid rotary cosine row")?,
            sin: sin.try_into().map_err(|_| "Invalid rotary sine row")?,
        })
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCommit {
    Inline,
    AfterHandoff,
}

#[derive(Clone, Copy)]
enum AttentionInput<'a, 'graph> {
    Host(&'a [u8]),
    Device(&'a Port<'graph>),
}

/// Causal attention bound to the fixed dimensions of a specific model package.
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
    current_row: bool,
    keys: Vec<u16>,
    values: Vec<u16>,
    mode: KvMode,
    initialized: bool,
    prepared: Option<PreparedPosition>,
    failed: bool,
    profile: Option<KvProfile>,
}

impl<'graph> AttentionStep<'graph> {
    pub fn new(graph: &'graph Graph) -> Result<Self, String> {
        Self::with_mode(graph, KvMode::Full)
    }

    pub fn with_mode(graph: &'graph Graph, mode: KvMode) -> Result<Self, String> {
        Self::with_context(graph, mode, CAPACITY as usize)
    }

    pub fn with_context(
        graph: &'graph Graph,
        mode: KvMode,
        capacity: usize,
    ) -> Result<Self, String> {
        Self::bind(graph, mode, capacity, false)
    }

    fn bind(
        graph: &'graph Graph,
        mode: KvMode,
        capacity: usize,
        current_row: bool,
    ) -> Result<Self, String> {
        validate_capacity(capacity)?;
        if current_row && (mode != KvMode::Ranged || capacity != 512) {
            return Err("A current-row KV graph requires the C512 ranged layout".into());
        }
        let capacity = capacity as u32;
        let present_words = (HEADS * capacity * HEAD_WIDTH) as usize;
        let past = [1, 1, capacity - 1, HEAD_WIDTH, LANES];
        let present = [1, HEADS, if current_row { 1 } else { capacity }, HEAD_WIDTH];
        Ok(Self {
            graph,
            current_row,
            hidden: graph.bind("hidden", false, ATTENTION_BYTES)?,
            cos: graph.bind("cos", false, ROTARY_BYTES)?,
            sin: graph.bind("sin", false, ROTARY_BYTES)?,
            past_k: graph.bind_fp16_tensor("past_k", false, TensorLayout::Nc1hwc2, &past)?,
            past_v: graph.bind_fp16_tensor("past_v", false, TensorLayout::Nc1hwc2, &past)?,
            mask: graph.bind_fp16_tensor(
                "mask",
                false,
                TensorLayout::Nc1hwc2,
                &[1, 1, 1, capacity, LANES],
            )?,
            attention: graph.bind("attention", true, ATTENTION_BYTES)?,
            present_k: graph.bind_fp16_tensor("present_k", true, TensorLayout::Nchw, &present)?,
            present_v: graph.bind_fp16_tensor("present_v", true, TensorLayout::Nchw, &present)?,
            cache: AttentionCache::new(
                capacity as usize,
                HEADS as usize,
                HEAD_WIDTH as usize,
                LANES as usize,
            )?,
            keys: vec![0; present_words],
            values: vec![0; present_words],
            mode,
            initialized: false,
            prepared: None,
            failed: false,
            profile: None,
        })
    }

    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        self.prepared = None;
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
        self.prepared = None;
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

    fn prepare_position(&mut self, position: usize, cos: &[u8], sin: &[u8]) -> Result<(), String> {
        if self.mode != KvMode::Ranged
            || self.prepared.is_some()
            || position != self.cache.occupied()
        {
            return Err("Unexpected attention preparation request".into());
        }
        let prepared = PreparedPosition::new(position, cos, sin)?;
        self.initialize()?;
        let (_, _, mask) = self.cache.inputs()?;
        self.failed = true;
        self.cos.write_row(cos)?;
        self.sin.write_row(sin)?;
        self.mask.write(mask)?;
        self.prepared = Some(prepared);
        self.failed = false;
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
            KvMode::Ranged if self.current_row => {
                // Read both outputs before committing either input. The packed cache
                // still has the same head stride and append policy as dense replay.
                let mut row = [0u16; (HEADS * HEAD_WIDTH) as usize];
                for (port, scratch) in [
                    (&self.present_k, &mut self.keys),
                    (&self.present_v, &mut self.values),
                ] {
                    port.read(&mut row)?;
                    if row.iter().any(|v| v & 0x7c00 == 0x7c00) {
                        return Err("Nonfinite current KV row".into());
                    }
                    for (head, values) in row.chunks_exact(HEAD_WIDTH as usize).enumerate() {
                        scratch[self.cache.present_row(head)].copy_from_slice(values);
                    }
                }
                if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                    let bytes =
                        self.present_k.allocation_bytes() + self.present_v.allocation_bytes();
                    profile.read.record(start, 2, bytes);
                }
            }
            KvMode::Ranged => {
                for head in 0..HEADS as usize {
                    let range = self.cache.present_row(head);
                    let first = range.start;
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
        let elapsed = self.evaluate(hidden, cos, sin)?;
        self.read_present()?;
        // Consume the result before KV writes invalidate the core's outputs.
        consume(&self.attention)?;
        self.update_cache(capture)?;
        Ok(elapsed)
    }

    fn evaluate(
        &mut self,
        hidden: AttentionInput<'_, 'graph>,
        cos: &[u8],
        sin: &[u8],
    ) -> Result<Duration, String> {
        self.initialize()?;
        let position = self.cache.occupied();
        let (keys, values, mask) = self.cache.inputs()?;
        self.failed = true;
        if let AttentionInput::Host(bytes) = hidden {
            self.hidden.write_row(bytes)?;
        }
        let prepared = self.prepared.take();
        if let Some(ready) = &prepared {
            if ready.position != position || ready.cos != cos || ready.sin != sin {
                return Err("Attention position inputs do not match the prepared row".into());
            }
        } else {
            self.cos.write_row(cos)?;
            self.sin.write_row(sin)?;
        }
        if self.mode == KvMode::Full {
            let start = self.profile.as_ref().map(|_| Instant::now());
            self.past_k.write(keys)?;
            self.past_v.write(values)?;
            if let (Some(profile), Some(start)) = (&mut self.profile, start) {
                let bytes = self.past_k.allocation_bytes() + self.past_v.allocation_bytes();
                profile.write.record(start, 2, bytes);
            }
        }
        if prepared.is_none() {
            self.mask.write(mask)?;
        }

        let start = Instant::now();
        match hidden {
            AttentionInput::Host(_) => self.graph.run()?,
            AttentionInput::Device(port) => self.graph.run_with_rows([(port, &self.hidden)])?,
        }
        // Stay invalid for subsequent calls until the cache update succeeds.
        Ok(start.elapsed())
    }

    fn update_cache(&mut self, capture: bool) -> Result<(), String> {
        // The compact graph returns only the final slot. For untimed snapshots
        // reconstruct the earlier slots from the input that this call consumed.
        if capture && self.current_row {
            let (keys, values) = self.cache.snapshot_prefix()?;
            let stride = (self.capacity() - 1) * HEAD_WIDTH as usize;
            for (source, target) in [(keys, &mut self.keys), (values, &mut self.values)] {
                for (prefix, head) in source
                    .chunks_exact(stride)
                    .zip(target.chunks_exact_mut(stride + HEAD_WIDTH as usize))
                {
                    head[..stride].copy_from_slice(prefix);
                }
            }
        }
        let position = self.cache.occupied();
        let start = self.profile.as_ref().map(|_| Instant::now());
        self.cache.append(&self.keys, &self.values)?;
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.append += start.elapsed();
        }
        // Finish all output reads before writes invalidate the graph's output readiness.
        // A diagnostic snapshot must not replace the data used for the actual append.
        if capture && !self.current_row && self.mode == KvMode::Ranged {
            let scratch = |tensor: &[u16], head: usize| {
                let mut row = [0; HEAD_WIDTH as usize];
                row.copy_from_slice(&tensor[self.cache.present_row(head)]);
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
        if self.mode != KvMode::Full && position < self.capacity() - 1 {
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
        Ok(())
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
    pending_commit: Option<usize>,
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
        Self::with_context(pre, core, post, mode, CAPACITY as usize)
    }

    pub fn with_context(
        pre: &'graph Graph,
        core: &'graph Graph,
        post: &'graph Graph,
        mode: KvMode,
        capacity: usize,
    ) -> Result<Self, String> {
        Self::bind(
            pre,
            post,
            AttentionStep::with_context(core, mode, capacity)?,
        )
    }

    /// The graph returns just the new K and V for each head. Historical KV
    /// stays in the existing C512 input buffers, with the normal cache layout.
    pub fn with_current_row(
        pre: &'graph Graph,
        core: &'graph Graph,
        post: &'graph Graph,
    ) -> Result<Self, String> {
        Self::bind(
            pre,
            post,
            AttentionStep::bind(core, KvMode::Ranged, 512, true)?,
        )
    }

    fn bind(
        pre: &'graph Graph,
        post: &'graph Graph,
        step: AttentionStep<'graph>,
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
            step,
            device_rows: false,
            pending_commit: None,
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
        self.pending_commit = None;
        self.failed = false;
    }

    pub fn initialize_kv(&mut self) -> Result<(), String> {
        if let Err(error) = self.step.initialize() {
            self.failed = true;
            return Err(error);
        }
        Ok(())
    }

    /// Upload position-only inputs before the hidden row arrives. This neither
    /// advances KV nor predicts any token. The matching execution consumes them.
    pub fn prepare_position(
        &mut self,
        position: usize,
        cos: &[u8],
        sin: &[u8],
    ) -> Result<(), String> {
        if self.failed || !self.device_rows {
            return Err("Attention preparation requires a healthy device-row layer".into());
        }
        // A partial upload invalidates the whole layer, including access to
        // its host mirror, until an explicit reset or verified prefix restore.
        self.failed = true;
        self.step.prepare_position(position, cos, sin)?;
        self.failed = false;
        Ok(())
    }

    /// Capture the two live lanes of the host KV mirror in the dense prefix
    /// layout accepted by restore_prefix. Unoccupied positions stay zero.
    pub fn snapshot_prefix(&self, occupied: usize) -> Result<(Vec<u16>, Vec<u16>), String> {
        if self.failed || occupied != self.step.cache.occupied() {
            return Err("Invalid attention checkpoint position".into());
        }
        self.step.cache.snapshot_prefix()
    }

    pub fn restore_prefix(
        &mut self,
        occupied: usize,
        keys: &[u16],
        values: &[u16],
    ) -> Result<(), String> {
        self.failed = true;
        self.step.restore_prefix(occupied, keys, values)?;
        self.pending_commit = None;
        self.initialize_kv()?;
        self.failed = false;
        Ok(())
    }

    pub fn enable_kv_profile(&mut self) {
        self.step.profile = Some(KvProfile::default());
    }

    pub fn kv_profile(&self) -> Option<&KvProfile> {
        self.step.profile.as_ref()
    }

    fn check_device_position(&self, position: usize) -> Result<(), String> {
        if self.failed
            || !self.device_rows
            || self.step.mode != KvMode::Ranged
            || position != self.step.cache.occupied()
        {
            return Err(
                "Expected the current ranged device row of a healthy attention layer".into(),
            );
        }
        Ok(())
    }

    /// Execute a same-worker DeltaNet and attention pair. Both attention graphs
    /// borrow the same completed row, and only the final result returns to the host.
    pub fn run_after_delta(
        &mut self,
        delta: &mut DeltaLayer<'graph>,
        team: Option<&DeltaTeam>,
        position: usize,
        hidden: &mut [u8],
        rotary: (&[u8], &[u8]),
        commit: KvCommit,
        capture: bool,
    ) -> Result<Option<&AttentionStep<'graph>>, String> {
        self.check_device_position(position)?;
        let deferred = (commit == KvCommit::AfterHandoff).then_some(position);
        // A deferred step cannot expose state until commit_position completes.
        let capture_now = capture && deferred.is_none();
        delta.forward_row(hidden, team, |row, output| {
            self.run_step(
                AttentionInput::Device(row),
                rotary.0,
                rotary.1,
                output,
                capture_now,
                deferred,
            )
        })?;
        Ok(capture_now.then_some(&self.step))
    }

    /// Publish only the hidden output. The same owner must finish this
    /// position before exposing its KV state or starting another graph step.
    pub fn run_before_commit(
        &mut self,
        position: usize,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<(), String> {
        self.check_device_position(position)?;
        self.run_step(
            AttentionInput::Host(hidden),
            cos,
            sin,
            output,
            false,
            Some(position),
        )
    }

    pub fn commit_position(
        &mut self,
        position: usize,
        capture: bool,
    ) -> Result<&AttentionStep<'graph>, String> {
        if self.pending_commit.take() != Some(position) {
            return Err("Missing or out-of-order attention commit".into());
        }
        self.step.read_present()?;
        self.step.update_cache(capture)?;
        self.failed = false;
        Ok(&self.step)
    }

    pub fn run(
        &mut self,
        hidden: &[u8],
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
    ) -> Result<(), String> {
        self.run_step(AttentionInput::Host(hidden), cos, sin, output, false, None)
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
        self.run_step(AttentionInput::Host(hidden), cos, sin, output, true, None)?;
        Ok(&self.step)
    }

    fn run_step(
        &mut self,
        hidden: AttentionInput<'_, 'graph>,
        cos: &[u8],
        sin: &[u8],
        output: &mut [u8],
        capture: bool,
        deferred: Option<usize>,
    ) -> Result<(), String> {
        if self.failed {
            return Err("Qwen4 attention layer must reset after a failed step".into());
        }
        let width = match hidden {
            AttentionInput::Host(row) => row.len(),
            AttentionInput::Device(row) => row.row_bytes(),
        };
        if width != STREAM_BYTES || output.len() != STREAM_BYTES {
            return Err("Unexpected Qwen4 hyper-connection row size".into());
        }
        self.failed = true;
        if self.device_rows {
            match hidden {
                AttentionInput::Host(bytes) => {
                    self.pre
                        .run_with_shared_input(&self.post_hidden, &self.pre_hidden, bytes)?
                }
                AttentionInput::Device(row) => self.pre.run_with_rows([(row, &self.pre_hidden)])?,
            }
            let consume = |attention: &Port<'graph>| {
                let activation = (attention, &self.post_attention);
                let scales = (&self.pre_scales, &self.post_scales);
                match hidden {
                    AttentionInput::Host(_) => self.post.run_with_rows([activation, scales]),
                    AttentionInput::Device(row) => {
                        self.post
                            .run_with_rows([activation, scales, (row, &self.post_hidden)])
                    }
                }
            };
            let input = AttentionInput::Device(&self.mixed);
            if deferred.is_some() {
                self.step.evaluate(input, cos, sin)?;
                consume(&self.step.attention)?;
            } else {
                self.step.execute(input, cos, sin, capture, consume)?;
            }
        } else {
            let AttentionInput::Host(hidden) = hidden else {
                return Err("Borrowed attention inputs require device rows".into());
            };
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
        self.pending_commit = deferred;
        self.failed = deferred.is_some();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_scratch_rows_pack_distinct_keys_and_values_through_the_final_position() {
        for (capacity, offsets) in [
            (128, [65024, 130560]),
            (512, [261632, 523776]),
            (1024, [523776, 1048064]),
            (2048, [1048064, 2096640]),
        ] {
            validate_capacity(capacity).unwrap();
            let mut cache = AttentionCache::new(
                capacity,
                HEADS as usize,
                HEAD_WIDTH as usize,
                LANES as usize,
            )
            .unwrap();
            let mut keys = vec![0; 2 * capacity * 256];
            let mut values = keys.clone();
            for (head, offset) in offsets.into_iter().enumerate() {
                assert_eq!(cache.present_row(head).start * 2, offset);
            }
            for position in 0..capacity - 1 {
                for head in 0..2 {
                    for (column, index) in cache.present_row(head).enumerate() {
                        let tag = (position + 1024 * head + column + 1) as u16;
                        keys[index] = tag;
                        values[index] = !tag;
                    }
                }
                cache.append(&keys, &values).unwrap();
                let (past_k, past_v, mask) = cache.inputs().unwrap();
                assert_eq!(past_k.len() * 2, (capacity - 1) * 8192);
                assert_eq!(mask.len() * 2, capacity * 32);
                assert_eq!(mask[position * 16], 0);
                for column in [0, 128, 255] {
                    let first = position * STRIPE + column * 16;
                    let tag = (position + column + 1) as u16;
                    assert_eq!(past_k[first..first + 2], [tag, tag + 1024]);
                    assert_eq!(past_v[first..first + 2], [!tag, !(tag + 1024)]);
                    assert_eq!(past_k[first + 2..first + 16], [0; 14]);
                    assert_eq!(past_v[first + 2..first + 16], [0; 14]);
                }
            }
            assert!(cache.inputs().unwrap().2.iter().all(|&lane| lane == 0));
            cache.append(&keys, &values).unwrap();
            assert_eq!(cache.occupied(), capacity);
            assert!(cache.inputs().is_err());
            assert!(cache.append(&keys, &values).is_err());
            cache.reset();
            assert_eq!(cache.occupied(), 0);
            assert_ne!(cache.inputs().unwrap().2[0], 0);
        }
    }
}
