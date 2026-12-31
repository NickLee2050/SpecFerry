//! Synchronized, untimed boundary checks for the two-turn native W8 conversation.
//! Only the file destinations and progress travel through the pipeline. Tensors
//! remain with the worker that owns each graph.

use super::layers::Decoder;
use super::package::{HISTORY_EOS, LAYERS};
use super::Result;
use specferry_rk1828::runtime::generation::Generation;
use specferry_rk1828::runtime::tensor::{save_results, write_words};
use std::fs;
use std::path::{Path, PathBuf};

pub(super) struct Checkpoint {
  directory: PathBuf,
  reference: Option<PathBuf>,
  tokens: Vec<u32>,
  next_layer: usize,
  payloads: usize,
  difference: Option<String>,
}

impl Checkpoint {
  pub fn new(
    root: &Path,
    turn: usize,
    retain: bool,
    prompt: &[u32],
    result: &Generation,
  ) -> Result<Self> {
    if result.ids.is_empty() || !result.stop_reason.is_generation() || prompt.is_empty() {
      return Err("A conversation checkpoint requires a completed generation".into());
    }
    let replay = root.join(format!("replay-{turn}"));
    let directory = if retain {
      root.join(format!("retain-{turn}"))
    } else {
      replay.clone()
    };
    fs::create_dir(&directory)?;
    Ok(Self {
      directory,
      reference: retain.then_some(replay),
      tokens: [prompt, result.ids.as_slice()].concat(),
      next_layer: 0,
      payloads: 0,
      difference: None,
    })
  }

  pub fn committed(&self) -> usize {
    self.tokens.len() - 1
  }

  fn save<T: Copy, const N: usize>(
    &mut self,
    name: &str,
    data: &[T],
    encode: fn(T) -> [u8; N],
  ) -> Result<()> {
    if data.is_empty() {
      return Err(format!("Empty conversation state {name}").into());
    }
    write_words(&self.directory.join(name), data, encode)?;
    self.payloads += 1;
    // Finish writing the retained boundary even after detecting a difference.
    if let Some(reference) = &self.reference {
      let bytes = fs::read(reference.join(name))?;
      if bytes.len() != data.len() * N {
        self
          .difference
          .get_or_insert_with(|| format!("{name} size"));
      } else if let Some(index) = data
        .iter()
        .zip(bytes.chunks_exact(N))
        .position(|(&value, expected)| encode(value) != expected)
      {
        self
          .difference
          .get_or_insert_with(|| format!("{name} element {index}"));
      }
    }
    Ok(())
  }

  fn fp16(&mut self, name: &str, data: &[u16]) -> Result<()> {
    self.save(name, data, u16::to_le_bytes)?;
    if data.iter().any(|word| word & 0x7c00 == 0x7c00) {
      return Err(format!("Non-finite conversation state {name}").into());
    }
    Ok(())
  }

  pub fn front(&mut self, previous: &[u32], ple: &[u16]) -> Result<()> {
    self.save("ngram.u32", previous, u32::to_le_bytes)?;
    let committed = &self.tokens[..self.committed()];
    let expected = committed
      .iter()
      .copied()
      .rev()
      .take_while(|&id| id != HISTORY_EOS)
      .chain(std::iter::repeat(HISTORY_EOS))
      .take(previous.len());
    if !previous.iter().copied().eq(expected) {
      return Err("N-gram state differs from the committed conversation tokens".into());
    }
    self.fp16("ple.f16", ple)
  }

  pub fn layer(&mut self, index: usize, layer: &Decoder<'_>) -> Result<()> {
    if self.next_layer != index {
      return Err("Missing or out-of-order conversation layer".into());
    }
    match layer {
      Decoder::Delta(delta) => {
        let (taps, state) = delta.snapshot()?;
        for (part, data) in [("conv", taps), ("recur", state)] {
          let name = format!("layer-{index:02}-{part}.f32");
          self.save(&name, &data, f32::to_le_bytes)?;
          if data.iter().any(|v| !v.is_finite()) {
            return Err(format!("Non-finite conversation state {name}").into());
          }
        }
      }
      Decoder::Attention(attention) => {
        let (keys, values) = attention.snapshot_prefix(self.committed())?;
        self.fp16(&format!("layer-{index:02}-key.f16"), &keys)?;
        self.fp16(&format!("layer-{index:02}-value.f16"), &values)?;
      }
    }
    self.next_layer += 1;
    Ok(())
  }

  pub fn finish(mut self, result: &Generation) -> Result<()> {
    let tokens = std::mem::take(&mut self.tokens);
    self.save("tokens.u32", &tokens, u32::to_le_bytes)?;
    if self.next_layer != LAYERS || self.payloads != 3 + 2 * LAYERS {
      return Err("Incomplete Qwen4 conversation checkpoint".into());
    }
    let committed = tokens.len() - 1;
    let input = tokens.len() - result.ids.len();
    let index = format!(
      "input_tokens\toutput_tokens\tcommitted_rows\tstop_reason\n{input}\t{}\t{committed}\t{}\n",
      result.ids.len(),
      result.stop_reason.label()
    );
    save_results(&self.directory.join("state.tsv"), index.as_bytes())?;
    let state = if let Some(reference) = &self.reference {
      if fs::read(reference.join("state.tsv"))? != index.as_bytes() {
        self.difference.get_or_insert_with(|| "state.tsv".into());
      }
      "matched"
    } else {
      "recorded"
    };
    if let Some(diff) = self.difference {
      return Err(format!("Qwen4 conversation state differs at {diff}").into());
    }
    println!(
      "history_state={state} committed_rows={committed} state_payloads={}",
      self.payloads
    );
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use specferry_rk1828::runtime::generation::{GenerationPolicy, Mode};

  #[test]
  fn conversation_snapshot_detects_bit_changes_and_does_not_commit_the_last_prediction() {
    let root = std::env::temp_dir().join(format!("qwen4-history-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let policy = GenerationPolicy::new(248320, &[HISTORY_EOS], 128).unwrap();
    let prompt = [1, HISTORY_EOS, 9];
    let output = policy
      .run(&prompt, Mode::Generate(1), 0, |_, _, _| Ok(Some(11)))
      .unwrap();
    let new = |turn, retain| Checkpoint::new(&root, turn, retain, &prompt, &output);
    let mut first = new(1, false).unwrap();
    assert_eq!(first.committed(), 3);
    assert!(new(1, false).is_err());
    first.front(&[9, HISTORY_EOS], &[0, 1]).unwrap();
    first.save("test.f32", &[1., 0.], f32::to_le_bytes).unwrap();
    let mut second = new(1, true).unwrap();
    second.front(&[9, HISTORY_EOS], &[0, 1]).unwrap();
    assert!(second.difference.is_none());
    second
      .save("test.f32", &[1., -0.], f32::to_le_bytes)
      .unwrap();
    assert_eq!(second.difference.as_deref(), Some("test.f32 element 1"));
    assert!(first.finish(&output).is_err());
    let mut wrong = new(2, false).unwrap();
    assert!(wrong.front(&[11, 9], &[0, 1]).is_err());
    assert!(wrong.fp16("nonfinite.f16", &[0x7c00]).is_err());
    fs::remove_dir_all(root).unwrap();
  }
}
