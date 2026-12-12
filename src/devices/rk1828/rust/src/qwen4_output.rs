use crate::fp16::to_float;
use crate::graph::{Graph, Port};

pub const HIDDEN_BYTES: usize = 8192 * 2;
pub const LOGIT_BYTES: usize = 248320 * 2;
const MIXED_BYTES: usize = 2048 * 2;

pub struct OutputHead<'graph> {
    mixer: &'graph Graph,
    head: &'graph Graph,
    mixer_input: Port<'graph>,
    mixer_output: Port<'graph>,
    head_input: Port<'graph>,
    logits: Port<'graph>,
    mixed: Vec<u8>,
}

fn greedy(logits: &[u8]) -> Result<usize, String> {
    let mut best_index = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (index, raw) in logits.chunks_exact(2).enumerate() {
        let value = to_float(u16::from_le_bytes([raw[0], raw[1]]));
        if !value.is_finite() {
            return Err(format!(
                "The Qwen4 vocabulary output is non-finite at {index}"
            ));
        }
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    Ok(best_index)
}

impl<'graph> OutputHead<'graph> {
    pub fn new(mixer: &'graph Graph, head: &'graph Graph) -> Result<Self, String> {
        Ok(Self {
            mixer,
            head,
            mixer_input: mixer.bind("hidden", false, HIDDEN_BYTES)?,
            mixer_output: mixer.bind("mixed", true, MIXED_BYTES)?,
            head_input: head.bind("mixed", false, MIXED_BYTES)?,
            logits: head.bind("logits", true, LOGIT_BYTES)?,
            mixed: vec![0; MIXED_BYTES],
        })
    }

    /// Return the lowest token ID at the maximum finite logit.
    pub fn run(&mut self, hidden: &[u8], logits: &mut [u8]) -> Result<usize, String> {
        if hidden.len() != HIDDEN_BYTES || logits.len() != LOGIT_BYTES {
            return Err("Unexpected Qwen4 output head row size".into());
        }
        self.mixer_input.write_row(hidden)?;
        self.mixer.run()?;
        // Both are compact FP16 rows. The mixer exposes rank 3 and Gemm takes rank 2.
        self.mixer_output.read_row(&mut self.mixed)?;
        self.head_input.write_row(&self.mixed)?;
        self.head.run()?;
        self.logits.read_row(logits)?;
        greedy(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::greedy;

    #[test]
    fn selects_first_of_equal_finite_logits_and_rejects_nonfinite() {
        assert_eq!(greedy(&[0, 0xbc, 0, 0x3c, 0, 0x3c]).unwrap(), 1);
        assert!(greedy(&[0, 0xfc, 0, 0x3c]).is_err());
    }
}
