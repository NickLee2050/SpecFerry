use crate::fp16::{from_float, to_float};
use crate::graph::{Fp16Tensor, Graph, Port, TensorLayout};
use crate::qwen4_ple::{PleGate, PLE_STREAM_WIDTH, PLE_WIDTH};

const STREAM_BYTES: usize = PLE_STREAM_WIDTH * 2;
const NGRAM_BYTES: usize = PLE_WIDTH * 2;

pub struct PleLayer<'graph> {
    projections: &'graph Graph,
    tail: &'graph Graph,
    ngram_input: Port<'graph>,
    key: Port<'graph>,
    value: Port<'graph>,
    gated: Port<'graph>,
    normalized: Fp16Tensor<'graph>,
    past: Fp16Tensor<'graph>,
    present: Fp16Tensor<'graph>,
    output: Port<'graph>,
    gate: PleGate,
    key_bytes: Vec<u8>,
    value_bytes: Vec<u8>,
    gated_bytes: Vec<u8>,
    normalized_bytes: Vec<u8>,
    normalized_words: Vec<u16>,
    injection: Vec<u8>,
    failed: bool,
}

impl<'graph> PleLayer<'graph> {
    pub fn new(
        projections: &'graph Graph,
        tail: &'graph Graph,
        scales: &[f32],
    ) -> Result<Self, String> {
        if scales.len() != 3 * PLE_STREAM_WIDTH {
            return Err("Unexpected Qwen4 PLE scale count".into());
        }
        let (key_scale, rest) = scales.split_at(PLE_STREAM_WIDTH);
        let (query_scale, convolution_scale) = rest.split_at(PLE_STREAM_WIDTH);
        let state_shape = [1, PLE_STREAM_WIDTH as u32, 9];
        let past =
            tail.bind_fp16_tensor("past_ple", false, TensorLayout::Undefined, &state_shape)?;
        past.zero()?;
        Ok(Self {
            projections,
            tail,
            ngram_input: projections.bind("ngram_embedding", false, NGRAM_BYTES)?,
            key: projections.bind("key", true, STREAM_BYTES)?,
            value: projections.bind("value", true, NGRAM_BYTES)?,
            gated: tail.bind("gated", false, STREAM_BYTES)?,
            normalized: tail.bind_fp16_tensor(
                "normalized",
                false,
                TensorLayout::Undefined,
                &[1, PLE_STREAM_WIDTH as u32, 1],
            )?,
            past,
            present: tail.bind_fp16_tensor(
                "present_ple",
                true,
                TensorLayout::Undefined,
                &state_shape,
            )?,
            output: tail.bind("output", true, STREAM_BYTES)?,
            gate: PleGate::new(key_scale, query_scale, convolution_scale)?,
            key_bytes: vec![0; STREAM_BYTES],
            value_bytes: vec![0; NGRAM_BYTES],
            gated_bytes: vec![0; STREAM_BYTES],
            normalized_bytes: vec![0; STREAM_BYTES],
            normalized_words: vec![0; PLE_STREAM_WIDTH],
            injection: vec![0; STREAM_BYTES],
            failed: false,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.past.zero()?;
        self.failed = false;
        Ok(())
    }

    pub fn restore(&mut self, state: &[u16]) -> Result<(), String> {
        self.past.write(state)?;
        self.failed = false;
        Ok(())
    }

    /// Read the tail graph's completed history before the next input write.
    pub fn snapshot(&self) -> Result<Vec<u16>, String> {
        let mut state = vec![0; PLE_STREAM_WIDTH * 9];
        self.present.read(&mut state)?;
        Ok(state)
    }

    pub fn apply(&mut self, hidden: &mut [u8], ngram: &[u8]) -> Result<(), String> {
        if self.failed {
            return Err("Qwen4 PLE must reset after a failed step".into());
        }
        if hidden.len() != STREAM_BYTES || ngram.len() != NGRAM_BYTES {
            return Err("Unexpected Qwen4 PLE input row width".into());
        }
        self.failed = true;
        self.ngram_input.write_row(ngram)?;
        self.projections.run()?;
        self.key.read_row(&mut self.key_bytes)?;
        self.value.read_row(&mut self.value_bytes)?;
        self.gate.run(
            hidden,
            &self.key_bytes,
            &self.value_bytes,
            &mut self.gated_bytes,
            &mut self.normalized_bytes,
        )?;
        for (word, raw) in self
            .normalized_words
            .iter_mut()
            .zip(self.normalized_bytes.chunks_exact(2))
        {
            *word = u16::from_le_bytes([raw[0], raw[1]]);
        }
        self.gated.write_row(&self.gated_bytes)?;
        self.normalized.write(&self.normalized_words)?;
        self.tail.run()?;
        self.output.read_row(&mut self.injection)?;
        self.present.commit_to(&self.past)?;
        for (word, injection) in hidden
            .chunks_exact_mut(2)
            .zip(self.injection.chunks_exact(2))
        {
            let value = to_float(u16::from_le_bytes([word[0], word[1]]));
            let residual = to_float(u16::from_le_bytes([injection[0], injection[1]]));
            word.copy_from_slice(&from_float(value + residual).to_le_bytes());
        }
        self.failed = false;
        Ok(())
    }
}
