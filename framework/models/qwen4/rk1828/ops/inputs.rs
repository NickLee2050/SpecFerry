use crate::fp16::from_float;
use crate::qwen4_ngram::{Bf16Table, NgramHistory};
use crate::timing::Activity;

pub const HIDDEN_BYTES: usize = 8192 * 2;
pub const PLE_BYTES: usize = 2048 * 2;
const STREAMS: usize = 4;
const HEADS: usize = 16;

/// Prepares one token's initial hyper-connection row and PLE embedding.
/// The caller supplies the pinned token and n-gram tables.
pub struct InputEncoder<'weights> {
  tokens: Bf16Table<'weights>,
  ngram: Bf16Table<'weights>,
  history: NgramHistory,
  token_buffer: [u8; HIDDEN_BYTES / STREAMS],
  ple_buffer: [u8; PLE_BYTES],
  failed: bool,
}

fn convert(source: &[u8], output: &mut [u8]) {
  for (raw, out) in source.chunks_exact(2).zip(output.chunks_exact_mut(2)) {
    let bits = u32::from(u16::from_le_bytes([raw[0], raw[1]])) << 16;
    out.copy_from_slice(&from_float(f32::from_bits(bits)).to_le_bytes());
  }
}

impl<'weights> InputEncoder<'weights> {
  pub fn new(
    tokens: Bf16Table<'weights>,
    ngram: Bf16Table<'weights>,
    history: NgramHistory,
  ) -> Result<Self, String> {
    if tokens.row_bytes() != HIDDEN_BYTES / STREAMS
      || ngram.row_bytes() != PLE_BYTES / HEADS
      || history.head_count() != HEADS
    {
      return Err("Unexpected Qwen4 text embedding table layout".into());
    }
    Ok(Self {
      tokens,
      ngram,
      history,
      token_buffer: [0; HIDDEN_BYTES / STREAMS],
      ple_buffer: [0; PLE_BYTES],
      failed: false,
    })
  }

  pub fn reset(&mut self) {
    self.history.reset();
    self.failed = false;
  }

  /// Most recent committed token first. EOS resets all history slots.
  pub fn previous_tokens(&self) -> Result<&[u32], String> {
    if self.failed {
      return Err("Cannot inspect a failed n-gram update".into());
    }
    Ok(self.history.previous_tokens())
  }

  pub fn write(&mut self, token: u32, hidden: &mut [u8], ple: &mut [u8]) -> Result<(), String> {
    let _timer = Activity::Encoder.start();
    if self.failed {
      return Err("Qwen4 input history must reset after a failed lookup".into());
    }
    if hidden.len() != HIDDEN_BYTES || ple.len() != PLE_BYTES {
      return Err("Unexpected Qwen4 hidden or PLE output width".into());
    }
    self
      .tokens
      .gather(&[u64::from(token)], &mut self.token_buffer)?;
    let mut indices = [0; HEADS];
    self.failed = true;
    self.history.push(token, &mut indices)?;
    self.ngram.gather(&indices, &mut self.ple_buffer)?;
    let (first, remainder) = hidden.split_at_mut(HIDDEN_BYTES / STREAMS);
    convert(&self.token_buffer, first);
    for stream in remainder.chunks_exact_mut(first.len()) {
      stream.copy_from_slice(first);
    }
    convert(&self.ple_buffer, ple);
    self.failed = false;
    Ok(())
  }
}
