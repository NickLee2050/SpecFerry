//! Four-card text deployment formats. Budgets and graph placement stay with the adapters.
use super::Family;
use crate::{generation::GenerationPolicy, Result};

pub const LONG_CAPACITIES: [usize; 3] = [512, 1024, 2048];
pub const M1_HEADS: usize = 4;
pub const UNIFIED_SPLIT_HEADS: usize = 8;

pub fn supported_capacity(capacity: usize) -> bool {
  capacity == 128 || LONG_CAPACITIES.contains(&capacity)
}

/// E4B C128 accepts the original pilot widths. Longer contexts require M1 and M128.
pub fn e4b_rows(capacity: usize, rows: usize) -> bool {
  (capacity == 128 && matches!(rows, 1 | 16 | 48 | 64))
    || (LONG_CAPACITIES.contains(&capacity) && matches!(rows, 1 | 128))
}

/// New exports must keep long-context readers separate. Older external banks are
/// checked with their reader overlay by the paired runner.
pub fn e4b_layout(capacity: usize, rows: usize, packed: bool, producers: bool) -> bool {
  e4b_rows(capacity, rows)
    && !(packed && producers)
    && !(rows == 1 && producers)
    && (capacity == 128 || (rows == 1 && packed) || (rows == 128 && producers))
}

/// Only the models with a complete four-card adapter have a package identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextModel {
  Qwen35,
  Qwen35Small,
  Gemma4,
  Gemma4Unified,
  Gemma4Moe,
}

impl TextModel {
  pub const ALL: [Self; 5] = [
    Self::Qwen35,
    Self::Qwen35Small,
    Self::Gemma4,
    Self::Gemma4Unified,
    Self::Gemma4Moe,
  ];

  pub const fn family(self) -> Family {
    match self {
      Self::Qwen35 => Family::Qwen,
      Self::Qwen35Small => Family::QwenSmall,
      Self::Gemma4 => Family::E4b,
      Self::Gemma4Unified => Family::Unified,
      Self::Gemma4Moe => Family::Moe,
    }
  }

  pub fn name(self) -> &'static str {
    match self {
      Self::Qwen35 => "qwen35-9b",
      Self::Qwen35Small => "qwen35-0.8b",
      Self::Gemma4 => "gemma4-e4b",
      Self::Gemma4Unified => "gemma4-12b",
      Self::Gemma4Moe => "gemma4-14b-a4b",
    }
  }

  pub fn stop_ids(self) -> &'static [u32] {
    match self {
      Self::Qwen35 | Self::Qwen35Small => &[248046, 248044],
      Self::Gemma4 | Self::Gemma4Moe | Self::Gemma4Unified => &[1, 106, 50],
    }
  }

  pub fn generation_policy(self, capacity: usize) -> Result<GenerationPolicy<'static>> {
    GenerationPolicy::new(
      self.family().dimensions().vocabulary,
      self.stop_ids(),
      capacity,
    )
  }

  pub fn head_width(self, hidden: usize, slices: usize) -> Result<u32> {
    let dims = self.family().dimensions();
    let split = self == Self::Gemma4Unified && slices == UNIFIED_SPLIT_HEADS;
    if hidden != dims.hidden || !(slices == M1_HEADS || split) {
      return Err("Unexpected final hidden width or vocabulary split".into());
    }
    Ok(dims.vocabulary / slices as u32)
  }

  pub fn suppressed_tokens(self) -> &'static [u32] {
    match self {
      Self::Gemma4Unified => &[258882, 258883],
      Self::Gemma4 | Self::Gemma4Moe | Self::Qwen35 | Self::Qwen35Small => &[],
    }
  }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Precision {
  W4A16,
  W6A16,
  W8A16,
}

impl Precision {
  pub fn label(self) -> &'static str {
    match self {
      Self::W4A16 => "W4A16",
      Self::W6A16 => "W6A16",
      Self::W8A16 => "W8A16",
    }
  }

  pub fn parse(name: &str) -> Result<Self> {
    match name {
      "w4a16" => Ok(Self::W4A16),
      "w6a16" => Ok(Self::W6A16),
      "w8a16" => Ok(Self::W8A16),
      _ => Err("Invalid RK1828 weight precision".into()),
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextProfile {
  pub model: TextModel,
  pub capacity: usize,
  pub precision: Precision,
}

impl TextProfile {
  pub fn new(model: TextModel, capacity: usize, precision: &str) -> Result<Self> {
    if !supported_capacity(capacity) {
      return Err("Unsupported text capacity".into());
    }
    let precision = Precision::parse(precision)?;
    if precision != Precision::W4A16 && capacity < 512 {
      return Err("Higher precision requires C512 or larger".into());
    }
    Ok(Self {
      model,
      capacity,
      precision,
    })
  }

  pub fn parse(header: &str) -> Result<Self> {
    let body = header
      .strip_prefix("specferry-")
      .and_then(|s| s.strip_suffix("-v1"))
      .ok_or("Unknown text package version")?;
    let (name, precision) = body.rsplit_once('-').ok_or("Missing text precision")?;
    let (name, capacity) = name.rsplit_once("-c").ok_or("Missing text capacity")?;
    let model = TextModel::ALL
      .into_iter()
      .find(|m| m.name() == name)
      .ok_or("Unknown text model")?;
    let n = capacity
      .parse::<usize>()
      .map_err(|_| "Unsupported text capacity")?;
    if capacity != n.to_string() {
      return Err("Unsupported text capacity".into());
    }
    Self::new(model, n, precision)
  }

  pub fn parse_m1(header: &str) -> Result<Self> {
    let packed = header.strip_suffix(" packed-m1");
    let profile = Self::parse(packed.unwrap_or(header))?;
    if profile.requires_packed_bank() != packed.is_some() {
      return Err(
        "Only a standalone E4B bank at C512 or larger requires the packed-m1 layout".into(),
      );
    }
    Ok(profile)
  }

  pub fn bank_id(self) -> String {
    let precision = self.precision.label().to_ascii_lowercase();
    format!("{}-c{}-{precision}-v1", self.model.name(), self.capacity)
  }

  pub fn header(self) -> String {
    format!("specferry-{}", self.bank_id())
  }

  pub fn m1_header(self) -> String {
    let mut header = self.header();
    if self.requires_packed_bank() {
      header.push_str(" packed-m1");
    }
    header
  }

  pub fn supports_pipeline(self) -> bool {
    self.model == TextModel::Qwen35
  }

  /// The 12B M128/M1 pair shares one set of weights. Separate wide graphs require W4A16.
  pub fn supports_unified(self, rows: usize, shape_pair: bool) -> bool {
    self.model == TextModel::Gemma4Unified
      && LONG_CAPACITIES.contains(&self.capacity)
      && if shape_pair {
        rows == 128
      } else {
        self.precision == Precision::W4A16 && matches!(rows, 64 | 128)
      }
  }

  pub fn requires_packed_bank(self) -> bool {
    self.model == TextModel::Gemma4 && self.capacity >= 512
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn m1_headers_round_trip_only_for_deployable_profiles() {
    for (model, label, layers, width, vocab) in [
      (TextModel::Qwen35, "qwen35-9b", 32, 4096, 248320),
      (TextModel::Qwen35Small, "qwen35-0.8b", 24, 1024, 248320),
      (TextModel::Gemma4, "gemma4-e4b", 42, 2560, 262144),
      (TextModel::Gemma4Unified, "gemma4-12b", 48, 3840, 262144),
      (TextModel::Gemma4Moe, "gemma4-14b-a4b", 30, 2816, 262144),
    ] {
      let dims = model.family().dimensions();
      assert_eq!(
        (dims.layers, dims.hidden, dims.vocabulary),
        (layers, width, vocab)
      );
      for capacity in [128, 512, 1024, 2048] {
        for precision in ["w4a16", "w6a16", "w8a16"] {
          let profile = TextProfile::new(model, capacity, precision);
          if capacity == 128 && precision != "w4a16" {
            assert!(profile.is_err());
            continue;
          }
          let profile = profile.unwrap();
          assert_eq!(
            profile.header(),
            format!("specferry-{label}-c{capacity}-{precision}-v1")
          );
          let header = profile.m1_header();
          assert_eq!(TextProfile::parse_m1(&header).unwrap(), profile);
          assert_eq!(
            header.ends_with(" packed-m1"),
            model == TextModel::Gemma4 && capacity >= 512
          );
        }
      }
    }
    for header in [
      "specferry-qwen35-0.8b-c128-w6a16-v1",
      "specferry-qwen35-9b-c0128-w4a16-v1",
      "specferry-gemma4-e4b-c512-w8a16-v1",
      "specferry-gemma4-12b-c512-w8a16-v1 packed-m1",
      "specferry-gemma4-14b-a4b-c512-w8a16-v2",
    ] {
      assert!(TextProfile::parse_m1(header).is_err(), "{header}");
    }
  }

  #[test]
  fn precision_does_not_imply_a_wide_bank() {
    for (precision, wide) in [("w4a16", true), ("w6a16", false), ("w8a16", false)] {
      let profile =
        TextProfile::parse(&format!("specferry-gemma4-12b-c512-{precision}-v1")).unwrap();
      assert_eq!(profile.supports_unified(128, false), wide);
      assert!(profile.supports_unified(128, true));
      assert!(!profile.supports_unified(64, true));
      assert!(!profile.supports_pipeline());
    }
    let readers = TextProfile::parse("specferry-gemma4-e4b-c512-w4a16-v1").unwrap();
    assert!(readers.requires_packed_bank());
    assert!(e4b_rows(readers.capacity, 128));
    assert!(!e4b_rows(readers.capacity, 64));
    assert!(!readers.supports_unified(128, true));
    let qwen = TextProfile::parse("specferry-qwen35-9b-c512-w6a16-v1").unwrap();
    assert!(qwen.supports_pipeline());
    let small = TextProfile::parse_m1("specferry-qwen35-0.8b-c2048-w6a16-v1").unwrap();
    assert!(!small.supports_pipeline());
    assert_eq!(small.model.head_width(1024, 4).unwrap(), 62080);
    assert!(small.model.head_width(4096, 4).is_err());
    assert!(!qwen.supports_unified(128, false));
    assert!(TextProfile::parse("specferry-qwen35-9b-c128-w6a16-v1").is_err());
  }
}
