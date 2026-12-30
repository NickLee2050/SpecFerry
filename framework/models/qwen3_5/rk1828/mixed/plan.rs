use super::{Result, TransferOrder, VOCABULARY};
use crate::fp16::from_float;
use crate::runtime::generation::{GenerationPolicy, Mode as GenerationMode};

pub(super) const CAP: usize = 128;
pub(super) const GROUPS: usize = 6;
pub(super) const STATES: usize = GROUPS * 8;
pub(super) const KV: usize = 2 * CAP * 256;
pub(super) const CONV: usize = 6144 * 4;
pub(super) const RECURRENT: usize = 16 * 128 * 128;
pub(super) type Half = [u8; 2];
pub(super) const ONE: Half = 0x3c00u16.to_le_bytes();

pub(super) struct Request {
  pub prompt: Vec<u32>,
  pub maximum: usize,
  pub stops: Vec<u32>,
}

impl Request {
  pub fn limit(&self) -> Result<usize> {
    if self.stops.is_empty() {
      return Err("Expected in-vocabulary stop IDs".into());
    }
    let policy = GenerationPolicy::new(VOCABULARY as u32, &self.stops, CAP)?;
    policy.validate(&self.prompt, GenerationMode::Generate(self.maximum))?;
    Ok(self.maximum.min(CAP - self.prompt.len() + 1))
  }

  pub fn stop_reason(&self, last: u32, count: usize) -> Result<&'static str> {
    if self.stops.contains(&last) {
      Ok("eos")
    } else if count == self.maximum {
      Ok("max_new_tokens")
    } else if self.prompt.len() + count == CAP + 1 {
      Ok("capacity")
    } else {
      Err("Unfinished mixed generation".into())
    }
  }
}

#[derive(Clone, Copy)]
pub(super) struct Mode {
  pub name: &'static str,
  pub single_row: bool,
  pub direct_head: bool,
  pub order: TransferOrder,
}

const fn mode(
  name: &'static str,
  single_row: bool,
  direct_head: bool,
  order: TransferOrder,
) -> Mode {
  Mode {
    name,
    single_row,
    direct_head,
    order,
  }
}

pub(super) const MODES: [Mode; 6] = [
  mode("serial", false, false, TransferOrder::Serial),
  mode("row", true, false, TransferOrder::Serial),
  mode("head", false, true, TransferOrder::Serial),
  mode("both", true, true, TransferOrder::Serial),
  mode("group", true, true, TransferOrder::Group),
  mode("tensor", true, true, TransferOrder::Tensor),
];

pub(super) fn layer_rows(index: usize) -> Result<usize> {
  match index {
    i if i >= GROUPS * 4 || i % 4 == 3 => Err("Expected a Qwen3.5 DeltaNet layer".into()),
    8 => Ok(16),
    i if i % 4 == 0 => Ok(64),
    _ => Ok(CAP),
  }
}

pub(super) fn selector_index(padding: usize, row: usize, token: usize) -> Result<usize> {
  if padding >= CAP || row >= CAP - padding || token >= VOCABULARY {
    return Err("Invalid batched embedding row".into());
  }
  Ok((padding + row) * CAP * 8 + row * 8 + token % 8)
}

pub(super) struct Positions {
  pub rows: usize,
  pub cosine: Vec<Half>,
  pub sine: Vec<Half>,
  pub mask: Vec<Half>,
  pub slots: Vec<Half>,
}

impl Positions {
  pub fn new(rows: usize) -> Result<Self> {
    if !matches!(rows, 1 | CAP) {
      return Err("Expected either packed M1 or causal M128 attention".into());
    }
    Ok(Self {
      rows,
      cosine: vec![[0; 2]; rows * 64],
      sine: vec![[0; 2]; rows * 64],
      mask: vec![[0; 2]; if rows == 1 { CAP } else { 4 * rows * CAP }],
      slots: vec![[0; 2]; CAP * rows],
    })
  }

  pub fn prepare(&mut self, position: usize, padding: usize) -> Result<()> {
    if position > CAP - self.rows || padding >= self.rows {
      return Err("Invalid attention position or padding".into());
    }
    self.slots.fill([0; 2]);
    let heads = if self.rows == 1 { 1 } else { 4 };
    for row in 0..self.rows {
      let at = position + row.saturating_sub(padding);
      for j in 0..64 {
        let angle = at as f32 / 10_000_000.0_f32.powf((2 * (j % 32)) as f32 / 64.);
        self.cosine[row * 64 + j] = from_float(angle.cos()).to_le_bytes();
        self.sine[row * 64 + j] = from_float(angle.sin()).to_le_bytes();
      }
      if row >= padding {
        self.slots[at * self.rows + row] = ONE;
      }
      for h in 0..heads {
        let begin = (row * heads + h) * CAP;
        self.mask[begin..=begin + at].fill([0; 2]);
        self.mask[begin + at + 1..begin + CAP].fill(0xfbffu16.to_le_bytes());
      }
    }
    Ok(())
  }
}
