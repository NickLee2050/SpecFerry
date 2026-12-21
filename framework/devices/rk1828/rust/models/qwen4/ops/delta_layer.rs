use crate::fp16::{from_float, to_float};
use crate::graph::{Fp16Tensor, Graph, Port, TensorLayout};
use crate::qwen4_delta::{DeltaM1, DeltaTeam};
use crate::timing::Activity;

const STREAM_WIDTH: usize = 8192;
const PROJECTION_WIDTH: usize = 12352;
const MIXER_WIDTH: usize = 4096;
const STREAMS: usize = 4;
pub const PREFILL_ROWS: usize = 8;

fn bind_block<'graph>(
    graph: &'graph Graph,
    name: &str,
    output: bool,
    width: usize,
) -> Result<Fp16Tensor<'graph>, String> {
    graph.bind_fp16_tensor(
        name,
        output,
        TensorLayout::Undefined,
        &[1, PREFILL_ROWS as u32, width as u32],
    )
}

struct BlockSuffix<'graph> {
    graph: &'graph Graph,
    mixer: Fp16Tensor<'graph>,
    residual: Fp16Tensor<'graph>,
    scales: Fp16Tensor<'graph>,
    output: Fp16Tensor<'graph>,
    mixed: Vec<u16>,
    injection: [u16; PREFILL_ROWS * STREAMS],
    result: Vec<u16>,
}

impl<'graph> BlockSuffix<'graph> {
    fn new(graph: &'graph Graph) -> Result<Self, String> {
        Ok(Self {
            graph,
            mixer: bind_block(graph, "delta", false, MIXER_WIDTH)?,
            residual: bind_block(graph, "hidden", false, STREAM_WIDTH)?,
            scales: bind_block(graph, "attn_scales", false, STREAMS)?,
            output: bind_block(graph, "output", true, STREAM_WIDTH)?,
            mixed: vec![0; PREFILL_ROWS * MIXER_WIDTH],
            injection: [0; PREFILL_ROWS * STREAMS],
            result: vec![0; PREFILL_ROWS * STREAM_WIDTH],
        })
    }

    fn run(&mut self, hidden: &[u16], output: &mut [u8]) -> Result<(), String> {
        self.mixer.write(&self.mixed)?;
        self.residual.write(hidden)?;
        self.scales.write(&self.injection)?;
        self.graph.run()?;
        self.output.read(&mut self.result)?;
        for (bytes, value) in output.chunks_exact_mut(2).zip(&self.result) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

struct BlockProjection<'graph> {
    graph: &'graph Graph,
    input: Fp16Tensor<'graph>,
    output: Fp16Tensor<'graph>,
    gate: &'graph Graph,
    gate_input: Port<'graph>,
    gate_output: Port<'graph>,
    inputs: Vec<u16>,
    projections: Vec<u16>,
    suffix: Option<BlockSuffix<'graph>>,
}

impl<'graph> BlockProjection<'graph> {
    fn new(
        graph: &'graph Graph,
        gate: &'graph Graph,
        suffix: Option<&'graph Graph>,
    ) -> Result<Self, String> {
        Ok(Self {
            graph,
            input: bind_block(graph, "hidden", false, STREAM_WIDTH)?,
            output: bind_block(graph, "projection", true, PROJECTION_WIDTH)?,
            gate,
            gate_input: gate.bind("hidden", false, STREAM_WIDTH * 2)?,
            gate_output: gate.bind("attn_scales", true, STREAMS * 2)?,
            inputs: vec![0; PREFILL_ROWS * STREAM_WIDTH],
            projections: vec![0; PREFILL_ROWS * PROJECTION_WIDTH],
            suffix: suffix.map(BlockSuffix::new).transpose()?,
        })
    }

    fn run(&mut self, hidden: &[u8]) -> Result<(), String> {
        for (word, bytes) in self.inputs.iter_mut().zip(hidden.chunks_exact(2)) {
            *word = u16::from_le_bytes([bytes[0], bytes[1]]);
        }
        self.input.write(&self.inputs)?;
        self.graph.run()?;
        self.output.read(&mut self.projections)
    }
}

/// One hybrid Qwen4 decoder layer. Device graphs hold all projection weights.
/// The host owns the recurrent state and uses the FP32 update between graphs.
pub struct DeltaLayer<'graph> {
    pre: &'graph Graph,
    post: &'graph Graph,
    joined_projection: bool,
    pre_input: Port<'graph>,
    pre_projection: Port<'graph>,
    pre_scales: Port<'graph>,
    post_mixer: Port<'graph>,
    post_residual: Port<'graph>,
    post_scales: Port<'graph>,
    post_output: Port<'graph>,
    device_rows: bool,
    block: Option<BlockProjection<'graph>>,
    delta: DeltaM1,
    projection_bytes: Vec<u8>,
    projection: Vec<f32>,
    mixer_bytes: Vec<u8>,
    mixer: Vec<f32>,
    failed: bool,
}

impl<'graph> DeltaLayer<'graph> {
    pub fn new(
        pre: &'graph Graph,
        post: &'graph Graph,
        state_weights: &[f32],
    ) -> Result<Self, String> {
        Self::bind(pre, post, state_weights, false)
    }

    /// Bind two M1 layers whose middle graph returns both the residual of
    /// the first layer and the projection and scales consumed by the second.
    pub fn joined_pair(
        pre: &'graph Graph,
        middle: &'graph Graph,
        post: &'graph Graph,
        weights: [&[f32]; 2],
    ) -> Result<[Self; 2], String> {
        if pre.core_mask().count_ones() != 1
            || pre.core_mask() != middle.core_mask()
            || pre.core_mask() != post.core_mask()
        {
            return Err("Joined DeltaNet layers require one common core".into());
        }
        let first = Self::new(pre, middle, weights[0])?.with_device_rows(true);
        let second = Self::bind(middle, post, weights[1], true)?.with_device_rows(true);
        Ok([first, second])
    }

    fn bind(
        pre: &'graph Graph,
        post: &'graph Graph,
        state_weights: &[f32],
        joined_projection: bool,
    ) -> Result<Self, String> {
        let scales = if joined_projection {
            "next_attn_scales"
        } else {
            "attn_scales"
        };
        Ok(Self {
            pre,
            post,
            joined_projection,
            pre_input: pre.bind("hidden", false, STREAM_WIDTH * 2)?,
            pre_projection: pre.bind("projection", true, PROJECTION_WIDTH * 2)?,
            pre_scales: pre.bind(scales, true, STREAMS * 2)?,
            post_mixer: post.bind("delta", false, MIXER_WIDTH * 2)?,
            post_residual: post.bind("hidden", false, STREAM_WIDTH * 2)?,
            post_scales: post.bind("attn_scales", false, STREAMS * 2)?,
            post_output: post.bind("output", true, STREAM_WIDTH * 2)?,
            device_rows: false,
            block: None,
            delta: DeltaM1::new(state_weights)?,
            projection_bytes: vec![0; PROJECTION_WIDTH * 2],
            projection: vec![0.0; PROJECTION_WIDTH],
            mixer_bytes: vec![0; MIXER_WIDTH * 2],
            mixer: vec![0.0; MIXER_WIDTH],
            failed: false,
        })
    }

    /// The W8 residual port holds one 16 KiB row in a 256 KiB allocation.
    /// Both the projection and suffix consume only that first row.
    pub fn enable_ranged_hidden(&mut self) -> Result<(), String> {
        if !self.device_rows || self.block.is_some() {
            return Err("Ranged hidden writes require device rows and M1 DeltaNet".into());
        }
        self.post_residual.enable_ranged_write(256 * 1024)
    }

    pub fn with_device_rows(mut self, enabled: bool) -> Self {
        self.device_rows = enabled;
        self
    }

    pub fn with_prefill(
        mut self,
        projection: &'graph Graph,
        gate: &'graph Graph,
        suffix: Option<&'graph Graph>,
    ) -> Result<Self, String> {
        self.block = Some(BlockProjection::new(projection, gate, suffix)?);
        Ok(self)
    }

    pub fn reset(&mut self) {
        self.delta.reset();
        self.failed = false;
    }

    pub fn snapshot(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.delta.snapshot()
    }

    pub fn restore(&mut self, convolution: &[f32], recurrent: &[f32]) -> Result<(), String> {
        self.delta.restore(convolution, recurrent)?;
        self.failed = false;
        Ok(())
    }

    pub fn run(&mut self, hidden: &[u8], output: &mut [u8]) -> Result<(), String> {
        self.run_with_team(hidden, output, None)
    }

    pub fn run_with_team(
        &mut self,
        hidden: &[u8],
        output: &mut [u8],
        team: Option<&DeltaTeam>,
    ) -> Result<(), String> {
        if output.len() != STREAM_WIDTH * 2 {
            return Err("Unexpected Qwen4 hyper-connection row size".into());
        }
        self.execute_row(hidden, team)?;
        self.post_output.read_row(output)?;
        self.failed = false;
        Ok(())
    }

    /// Lend the completed suffix row only within a synchronous downstream call.
    /// The original host row becomes reusable once both DeltaNet graphs complete.
    pub(crate) fn forward_row(
        &mut self,
        hidden: &mut [u8],
        team: Option<&DeltaTeam>,
        consume: impl FnOnce(&Port<'graph>, &mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self.device_rows || self.block.is_some() {
            return Err("Forwarding requires a device-row M1 DeltaNet layer".into());
        }
        self.execute_row(hidden, team)?;
        consume(&self.post_output, hidden)?;
        self.failed = false;
        Ok(())
    }

    // Leave the layer invalid until the host read or downstream consumption succeeds.
    fn execute_row(&mut self, hidden: &[u8], team: Option<&DeltaTeam>) -> Result<(), String> {
        if self.joined_projection {
            return Err("A joined projection requires its preceding DeltaNet layer".into());
        }
        if self.failed {
            return Err("Qwen4 layer must reset or restore state after a failed step".into());
        }
        if hidden.len() != STREAM_WIDTH * 2 {
            return Err("Unexpected Qwen4 hyper-connection row size".into());
        }
        self.failed = true;
        if self.device_rows {
            // Some suffixes require 256 KiB for the same logical 16 KiB row.
            // Borrow the larger suffix allocation, never the smaller projection.
            self.pre
                .run_with_shared_input(&self.post_residual, &self.pre_input, hidden)?;
        } else {
            self.pre_input.write_row(hidden)?;
            self.pre
                .run()
                .map_err(|error| format!("DeltaNet projection graph: {error}"))?;
        }
        self.advance_projection(team)?;
        self.finish(hidden, false)
    }

    /// The first layer owns the larger output backing until both consumers finish.
    pub fn run_after_delta(
        &mut self,
        first: &mut DeltaLayer<'graph>,
        hidden: &mut [u8],
        team: Option<&DeltaTeam>,
    ) -> Result<(), String> {
        if self.failed || !self.device_rows || self.block.is_some() {
            return Err("Linked DeltaNet requires healthy M1 device rows".into());
        }
        if self.joined_projection != std::ptr::eq(first.post, self.pre) {
            return Err("Mismatched DeltaNet producer and projection".into());
        }
        self.failed = true;
        first.forward_row(hidden, team, |row, output| {
            if !self.joined_projection {
                self.pre.run_with_rows([(row, &self.pre_input)])?;
            }
            self.advance_projection(team)?;
            self.post_mixer.write_row(&self.mixer_bytes)?;
            self.post.run_with_rows([
                (&self.pre_scales, &self.post_scales),
                (row, &self.post_residual),
            ])?;
            self.post_output.read_row(output)
        })?;
        self.failed = false;
        Ok(())
    }

    fn advance_projection(&mut self, team: Option<&DeltaTeam>) -> Result<(), String> {
        self.pre_projection.read_row(&mut self.projection_bytes)?;
        let conversion_and_state = Activity::Delta.start();
        for (value, raw) in self
            .projection
            .iter_mut()
            .zip(self.projection_bytes.chunks_exact(2))
        {
            *value = to_float(u16::from_le_bytes([raw[0], raw[1]]));
        }
        self.advance(team)?;
        drop(conversion_and_state);
        Ok(())
    }

    pub fn run_block(&mut self, hidden: &[u8], output: &mut [u8]) -> Result<(), String> {
        if self.failed {
            return Err("Qwen4 layer must reset or restore state after a failed block".into());
        }
        let row_bytes = STREAM_WIDTH * 2;
        if hidden.len() != PREFILL_ROWS * row_bytes || output.len() != hidden.len() {
            return Err("Unexpected Qwen4 DeltaNet prefill block size".into());
        }
        let block = self
            .block
            .as_mut()
            .ok_or("Missing DeltaNet prefill graphs")?;
        self.failed = true;
        block.run(hidden)?;
        if block.suffix.is_some() {
            self.run_block_suffix(hidden, output)?;
            self.failed = false;
            return Ok(());
        }
        for (index, (input, output)) in hidden
            .chunks_exact(row_bytes)
            .zip(output.chunks_exact_mut(row_bytes))
            .enumerate()
        {
            let block = self
                .block
                .as_ref()
                .expect("prefill graphs already validated");
            let start = index * PROJECTION_WIDTH;
            for (value, &word) in self
                .projection
                .iter_mut()
                .zip(&block.projections[start..start + PROJECTION_WIDTH])
            {
                *value = to_float(word);
            }
            self.advance(None)?;
            self.finish(input, true)?;
            self.post_output.read_row(output)?;
        }
        self.failed = false;
        Ok(())
    }

    fn run_block_suffix(&mut self, hidden: &[u8], output: &mut [u8]) -> Result<(), String> {
        let block = self
            .block
            .as_mut()
            .expect("prefill graphs already validated");
        let suffix = block
            .suffix
            .as_mut()
            .expect("block suffix already validated");
        for (index, row) in hidden.chunks_exact(STREAM_WIDTH * 2).enumerate() {
            let projection = index * PROJECTION_WIDTH;
            for (value, &word) in self
                .projection
                .iter_mut()
                .zip(&block.projections[projection..projection + PROJECTION_WIDTH])
            {
                *value = to_float(word);
            }
            self.delta.advance(&self.projection, &mut self.mixer)?;
            let mixer = index * MIXER_WIDTH;
            for (word, &value) in suffix.mixed[mixer..mixer + MIXER_WIDTH]
                .iter_mut()
                .zip(&self.mixer)
            {
                *word = from_float(value);
            }
            block.gate_input.write_row(row)?;
            block.gate.run()?;
            let mut gate_bytes = [0; STREAMS * 2];
            block.gate_output.read_row(&mut gate_bytes)?;
            let start = index * STREAMS;
            for (word, bytes) in suffix.injection[start..start + STREAMS]
                .iter_mut()
                .zip(gate_bytes.chunks_exact(2))
            {
                *word = u16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
        suffix.run(&block.inputs, output)
    }

    fn advance(&mut self, team: Option<&DeltaTeam>) -> Result<(), String> {
        match team {
            Some(team) => team.advance(&mut self.delta, &self.projection, &mut self.mixer)?,
            None => self.delta.advance(&self.projection, &mut self.mixer)?,
        }
        for (bytes, &value) in self.mixer_bytes.chunks_exact_mut(2).zip(&self.mixer) {
            bytes.copy_from_slice(&from_float(value).to_le_bytes());
        }
        Ok(())
    }

    fn finish(&self, hidden: &[u8], block: bool) -> Result<(), String> {
        if self.device_rows && !block {
            self.post_mixer.write_row(&self.mixer_bytes)?;
            return self
                .post
                .run_with_rows([(&self.pre_scales, &self.post_scales)]);
        }
        let scales = if block {
            // The original M1 gate preserves injection values at sigmoid saturation.
            let block = self
                .block
                .as_ref()
                .expect("prefill graphs already validated");
            block.gate_input.write_row(hidden)?;
            block.gate.run()?;
            &block.gate_output
        } else {
            &self.pre_scales
        };
        self.post_mixer.write_row(&self.mixer_bytes)?;
        self.post_residual.write_row(hidden)?;
        scales.transfer_to(&self.post_scales)?;
        self.post
            .run()
            .map_err(|error| format!("DeltaNet residual and MoE graph: {error}"))
    }
}
