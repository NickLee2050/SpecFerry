//! Validated Qwen4 embedding metadata and RoPE rows. Block replay only needs RoPE.
use super::package::{HISTORY_EOS, VOCAB};
use super::Result;
use specferry_rk1828::qwen4_attention_graph::ROTARY_BYTES;
use specferry_rk1828::qwen4_inputs::InputEncoder;
use specferry_rk1828::qwen4_ngram::NgramHistory;
use specferry_rk1828::runtime::package::numbers;
use specferry_rk1828::runtime::tensor::Bf16Table;
use std::fs;
use std::path::Path;

const TOKEN_COLUMNS: usize = 2048;
const NGRAM_COLUMNS: usize = 128;
const NGRAM_TABLE_ALIGNMENT: usize = 512;
const TOKEN_BYTES: usize = VOCAB as usize * TOKEN_COLUMNS * 2;

pub(super) struct RotaryTables {
    cos: Vec<u8>,
    sin: Vec<u8>,
}

impl RotaryTables {
    pub fn read(directory: &Path, capacity: usize) -> Result<Self> {
        let cos = fs::read(directory.join("rotary-cos.f16"))?;
        let sin = fs::read(directory.join("rotary-sin.f16"))?;
        if cos.len() != capacity * ROTARY_BYTES || sin.len() != cos.len() {
            return Err(format!("Expected Qwen4 rotary tables with {capacity} rows").into());
        }
        Ok(Self { cos, sin })
    }

    pub fn capacity(&self) -> usize {
        self.cos.len() / ROTARY_BYTES
    }

    pub fn row(&self, position: usize) -> (&[u8], &[u8]) {
        let start = position * ROTARY_BYTES;
        let end = start + ROTARY_BYTES;
        (&self.cos[start..end], &self.sin[start..end])
    }
}

struct NgramConfig {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<u64>,
}

impl NgramConfig {
    fn read(directory: &Path) -> Result<Self> {
        Ok(Self {
            multipliers: numbers(&fs::read_to_string(
                directory.join("ngram-multipliers.txt"),
            )?)?,
            sizes: numbers(&fs::read_to_string(directory.join("ngram-sizes.txt"))?)?,
            offsets: numbers(&fs::read_to_string(directory.join("ngram-offsets.txt"))?)?,
        })
    }

    fn history(&self) -> Result<NgramHistory> {
        if self.multipliers.len() != 3 {
            return Err("Expected Qwen4 bigram and trigram multipliers".into());
        }
        // History uses the checkpoint's separator, independently of generation stop IDs.
        Ok(NgramHistory::new(
            HISTORY_EOS,
            self.multipliers.clone(),
            8,
            &self.sizes,
            &self.offsets,
        )?)
    }

    fn check_sizes(&self, token_bytes: usize, ngram_bytes: usize) -> Result<()> {
        // The checkpoint pads its physical table beyond the last logical head.
        let table_bytes = self
            .sizes
            .iter()
            .try_fold(0usize, |rows, &size| {
                rows.checked_add(usize::try_from(size).ok()?)
            })
            .and_then(|rows| rows.checked_next_multiple_of(NGRAM_TABLE_ALIGNMENT))
            .and_then(|rows| rows.checked_mul(NGRAM_COLUMNS * 2));
        if token_bytes != TOKEN_BYTES || table_bytes != Some(ngram_bytes) {
            return Err("Unexpected Qwen4 input asset size".into());
        }
        Ok(())
    }
}

pub(super) struct InputAssets {
    tokens: Vec<u8>,
    ngram: Vec<u8>,
    config: NgramConfig,
    pub rotary: RotaryTables,
}

impl InputAssets {
    /// Check package dimensions offline without reading the large embedding payloads.
    pub fn check(root: &Path, capacity: usize) -> Result<()> {
        let directory = root.join("input-assets");
        let config = NgramConfig::read(&directory)?;
        config.history()?;
        RotaryTables::read(&directory, capacity)?;
        let bytes = |name| -> Result<usize> {
            let info = fs::metadata(directory.join(name))?;
            if !info.is_file() {
                return Err("Expected a regular embedding table".into());
            }
            Ok(info.len().try_into()?)
        };
        config.check_sizes(
            bytes("token-embedding.bf16")?,
            bytes("ngram-embedding.bf16")?,
        )
    }

    pub fn read(root: &Path, capacity: usize) -> Result<Self> {
        let directory = root.join("input-assets");
        let config = NgramConfig::read(&directory)?;
        let rotary = RotaryTables::read(&directory, capacity)?;
        let tokens = fs::read(directory.join("token-embedding.bf16"))?;
        let ngram = fs::read(directory.join("ngram-embedding.bf16"))?;
        config.check_sizes(tokens.len(), ngram.len())?;
        Ok(Self {
            tokens,
            ngram,
            config,
            rotary,
        })
    }

    pub fn encoder(&self) -> Result<InputEncoder<'_>> {
        Ok(InputEncoder::new(
            Bf16Table::new(&self.tokens, TOKEN_COLUMNS)?,
            Bf16Table::new(&self.ngram, NGRAM_COLUMNS)?,
            self.config.history()?,
        )?)
    }
}
