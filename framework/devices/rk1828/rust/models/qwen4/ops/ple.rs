use crate::fp16::{from_float, to_float};

const STREAMS: usize = 4;
pub const PLE_WIDTH: usize = 2048;
pub const PLE_STREAM_WIDTH: usize = STREAMS * PLE_WIDTH;
const NORM_EPS: f32 = 1e-6;

/// The host gate and normalization for one Qwen4 PLE decode position.
///
/// The projection graph consumes `ngram_embedding` and emits `key` and `value`.
/// The state graph consumes the resulting `gated` and `normalized` rows together
/// with its own `past_ple` convolution state. It emits `output` and `present_ple`.
pub struct PleGate {
    key_scale: Vec<f32>,
    query_scale: Vec<f32>,
    convolution_scale: Vec<f32>,
    keys: Vec<f32>,
    queries: Vec<f32>,
    values: Vec<f32>,
    gated: Vec<f32>,
    normalized: Vec<f32>,
}

impl PleGate {
    /// Each scale contains the exported FP32 factor `1 + checkpoint_weight`.
    pub fn new(
        key_scale: &[f32],
        query_scale: &[f32],
        convolution_scale: &[f32],
    ) -> Result<Self, String> {
        for scale in [key_scale, query_scale, convolution_scale] {
            if scale.len() != PLE_STREAM_WIDTH || scale.iter().any(|value| !value.is_finite()) {
                return Err("Expected finite FP32 PLE RMSNorm scales for all four streams".into());
            }
        }
        Ok(Self {
            key_scale: key_scale.to_vec(),
            query_scale: query_scale.to_vec(),
            convolution_scale: convolution_scale.to_vec(),
            keys: vec![0.0; PLE_STREAM_WIDTH],
            queries: vec![0.0; PLE_STREAM_WIDTH],
            values: vec![0.0; PLE_WIDTH],
            gated: vec![0.0; PLE_STREAM_WIDTH],
            normalized: vec![0.0; PLE_STREAM_WIDTH],
        })
    }

    /// Read and write packed little-endian FP16 rows with FP32 arithmetic between
    /// the graph boundaries. Normalize the unrounded gated result before writing
    /// either output. The two outputs have shapes `[1,1,8192]` and `[1,8192,1]`.
    pub fn run(
        &mut self,
        hidden: &[u8],
        key: &[u8],
        value: &[u8],
        gated: &mut [u8],
        normalized: &mut [u8],
    ) -> Result<(), String> {
        if gated.len() != PLE_STREAM_WIDTH * 2 || normalized.len() != PLE_STREAM_WIDTH * 2 {
            return Err("Unexpected Qwen4 PLE output row size".into());
        }
        read_fp16_row(hidden, &mut self.queries)?;
        read_fp16_row(key, &mut self.keys)?;
        read_fp16_row(value, &mut self.values)?;
        normalize_streams(&mut self.queries, &self.query_scale);
        normalize_streams(&mut self.keys, &self.key_scale);

        for ((query, key), stream) in self
            .queries
            .chunks_exact(PLE_WIDTH)
            .zip(self.keys.chunks_exact(PLE_WIDTH))
            .zip(self.gated.chunks_exact_mut(PLE_WIDTH))
        {
            let dot: f32 = query.iter().zip(key).map(|(query, key)| query * key).sum();
            let score = dot / (PLE_WIDTH as f32).sqrt();
            if !score.is_finite() {
                return Err("Non-finite Qwen4 PLE gate score".into());
            }
            // A zero score has an exact zero signed root in the model.
            let signed_root = if score == 0.0 {
                0.0
            } else {
                score.signum() * score.abs().max(NORM_EPS).sqrt()
            };
            let gate = (1.0 + (-signed_root).exp()).recip();
            for (output, value) in stream.iter_mut().zip(&self.values) {
                *output = value * gate;
            }
        }

        self.normalized.copy_from_slice(&self.gated);
        normalize_streams(&mut self.normalized, &self.convolution_scale);
        if self
            .gated
            .iter()
            .chain(&self.normalized)
            .any(|&value| from_float(value) & 0x7c00 == 0x7c00)
        {
            return Err("Qwen4 PLE output exceeds finite FP16 range".into());
        }
        write_fp16_row(&self.gated, gated);
        write_fp16_row(&self.normalized, normalized);
        Ok(())
    }
}

fn read_fp16_row(bytes: &[u8], row: &mut [f32]) -> Result<(), String> {
    if bytes.len() != row.len() * 2 {
        return Err("Unexpected Qwen4 PLE input row size".into());
    }
    for (output, bits) in row.iter_mut().zip(bytes.chunks_exact(2)) {
        let value = to_float(u16::from_le_bytes([bits[0], bits[1]]));
        if !value.is_finite() {
            return Err("Non-finite FP16 Qwen4 PLE input".into());
        }
        *output = value;
    }
    Ok(())
}

fn normalize_streams(row: &mut [f32], scale: &[f32]) {
    for (stream, scale) in row
        .chunks_exact_mut(PLE_WIDTH)
        .zip(scale.chunks_exact(PLE_WIDTH))
    {
        let square_sum: f32 = stream.iter().map(|value| value * value).sum();
        let inverse_rms = (square_sum / PLE_WIDTH as f32 + NORM_EPS).sqrt().recip();
        for (value, scale) in stream.iter_mut().zip(scale) {
            *value = (*value * inverse_rms) * scale;
        }
    }
}

fn write_fp16_row(row: &[f32], bytes: &mut [u8]) {
    for (bytes, &value) in bytes.chunks_exact_mut(2).zip(row) {
        bytes.copy_from_slice(&from_float(value).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{PleGate, PLE_STREAM_WIDTH, PLE_WIDTH};
    use crate::fp16::from_float;

    #[test]
    fn zero_score_keeps_half_the_value_in_each_stream() {
        let scale = vec![1.0; PLE_STREAM_WIDTH];
        let mut gate = PleGate::new(&scale, &scale, &scale).unwrap();
        let zero = vec![0; PLE_STREAM_WIDTH * 2];
        let value = from_float(2.0).to_le_bytes().repeat(PLE_WIDTH);
        let mut gated = zero.clone();
        let mut normalized = zero.clone();
        gate.run(&zero, &zero, &value, &mut gated, &mut normalized)
            .unwrap();
        let ones = from_float(1.0).to_le_bytes().repeat(PLE_STREAM_WIDTH);
        assert_eq!(gated, ones);
        assert_eq!(normalized, ones);
    }

    #[test]
    fn rejects_non_finite_inputs_before_writing_either_output() {
        let scale = vec![1.0; PLE_STREAM_WIDTH];
        let mut gate = PleGate::new(&scale, &scale, &scale).unwrap();
        let zero = vec![0; PLE_STREAM_WIDTH * 2];
        let invalid = from_float(f32::INFINITY).to_le_bytes().repeat(PLE_WIDTH);
        let mut gated = zero.clone();
        let mut normalized = zero.clone();
        assert!(gate
            .run(&zero, &zero, &invalid, &mut gated, &mut normalized)
            .is_err());
        assert_eq!(gated, zero);
        assert_eq!(normalized, zero);
    }
}
