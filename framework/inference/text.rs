//! Text checkpoint geometry. Exportable checkpoints need not have a device runner.
pub mod np101;
pub mod rk1828;

use crate::Result;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy)]
pub struct Dimensions {
  pub layers: usize,
  pub hidden: usize,
  pub vocabulary: u32,
}

pub const QWEN35_08B: Dimensions = Dimensions {
  layers: 24,
  hidden: 1024,
  vocabulary: 248_320,
};
pub const QWEN35_08B_INTERMEDIATE: usize = 3584;
pub const QWEN35_9B: Dimensions = Dimensions {
  layers: 32,
  hidden: 4096,
  vocabulary: QWEN35_08B.vocabulary,
};
pub const GEMMA4_E4B: Dimensions = Dimensions {
  layers: 42,
  hidden: 2560,
  vocabulary: 262_144,
};
pub const GEMMA4_12B: Dimensions = Dimensions {
  layers: 48,
  hidden: 3840,
  vocabulary: GEMMA4_E4B.vocabulary,
};
pub const GEMMA4_14B_A4B: Dimensions = Dimensions {
  layers: 30,
  hidden: 2816,
  vocabulary: GEMMA4_E4B.vocabulary,
};
pub const QWEN35_ROTARY_WIDTH: usize = 64;
pub const GEMMA4_FULL_WIDTH: usize = 512;
pub const GEMMA4_SLIDING_WIDTH: usize = 256;
pub const E4B_PLE_WIDTH: usize = 256;
pub const E4B_SHARED_LAYERS: usize = 18;
pub const E4B_PRODUCERS: usize = GEMMA4_E4B.layers - E4B_SHARED_LAYERS;

pub const fn qwen_delta_layer(index: usize) -> bool {
  index % 4 != 3
}

/// The serialized names are the existing offline graph request identifiers.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Family {
  Qwen,
  QwenSmall,
  E4b,
  Unified,
  Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Layer {
  pub kind: &'static str,
  pub owner: usize,
  pub heads: usize,
  pub width: usize,
}

impl Family {
  pub const fn dimensions(self) -> Dimensions {
    match self {
      Self::Qwen => QWEN35_9B,
      Self::QwenSmall => QWEN35_08B,
      Self::E4b => GEMMA4_E4B,
      Self::Unified => GEMMA4_12B,
      Self::Moe => GEMMA4_14B_A4B,
    }
  }

  pub fn qwen(self) -> bool {
    matches!(self, Self::Qwen | Self::QwenSmall)
  }

  pub fn window(self) -> Option<usize> {
    match self {
      Self::Qwen | Self::QwenSmall => None,
      Self::E4b => Some(512),
      Self::Unified | Self::Moe => Some(1024),
    }
  }

  pub fn layer(self, index: usize) -> Result<Layer> {
    if index >= self.dimensions().layers {
      return Err("Layer index outside checkpoint".into());
    }
    if self.qwen() && qwen_delta_layer(index) {
      return Ok(Layer {
        kind: "linear_attention",
        owner: index,
        heads: 0,
        width: 0,
      });
    }
    let local = !self.qwen() && index % 6 != 5;
    // E4B readers share the last producer of their own attention type.
    let owner = if self == Self::E4b {
      index.min(E4B_PRODUCERS - 1 - usize::from(local))
    } else {
      index
    };
    let (heads, width) = match (self, local) {
      (Self::Qwen, _) => (4, 256),
      (Self::QwenSmall, _) => (2, 256),
      (Self::E4b, true) => (2, GEMMA4_SLIDING_WIDTH),
      (_, true) => (8, GEMMA4_SLIDING_WIDTH),
      (Self::Unified, false) => (1, GEMMA4_FULL_WIDTH),
      (_, false) => (2, GEMMA4_FULL_WIDTH),
    };
    Ok(Layer {
      kind: if local {
        "sliding_attention"
      } else {
        "full_attention"
      },
      owner,
      heads,
      width,
    })
  }
}
