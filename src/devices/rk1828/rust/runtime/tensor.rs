//! Little-endian tensor files for offline fixtures and board diagnostics.
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn read_elements<T, const WIDTH: usize>(
    path: &Path,
    decode: fn([u8; WIDTH]) -> T,
) -> super::Result<Vec<T>> {
    let bytes = fs::read(path)?;
    if bytes.len() % WIDTH != 0 {
        return Err(format!("Partial {WIDTH}-byte tensor element in {}", path.display()).into());
    }
    Ok(bytes
        .chunks_exact(WIDTH)
        .map(|word| decode(word.try_into().unwrap()))
        .collect())
}

pub fn read_f32(path: &Path) -> super::Result<Vec<f32>> {
    read_elements(path, f32::from_le_bytes)
}

/// Keep the raw FP16/BF16 bit patterns intact, including signed zero.
pub fn read_words(path: &Path) -> super::Result<Vec<u16>> {
    read_elements(path, u16::from_le_bytes)
}

/// Fail on an existing file instead of overwriting a previous measurement.
pub fn save_results(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Stream snapshots without a second full-size state buffer.
pub fn write_words<T: Copy, const WIDTH: usize>(
    path: &Path,
    values: &[T],
    encode: fn(T) -> [u8; WIDTH],
) -> io::Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut buffer = BufWriter::new(file);
    for value in values {
        buffer.write_all(&encode(*value))?;
    }
    buffer.flush()
}

/// Row-major BF16 weights kept in the host's address space.
pub struct Bf16Table<'weights> {
    weights: &'weights [u8],
    row_bytes: usize,
}

impl<'weights> Bf16Table<'weights> {
    pub fn new(weights: &'weights [u8], columns: usize) -> Result<Self, String> {
        let row_bytes = columns
            .checked_mul(2)
            .ok_or("Embedding row width overflow")?;
        if row_bytes == 0 || weights.is_empty() || weights.len() % row_bytes != 0 {
            return Err("Invalid BF16 embedding table size".into());
        }
        Ok(Self { weights, row_bytes })
    }

    pub fn gather(&self, indices: &[u64], output: &mut [u8]) -> Result<(), String> {
        let row_count = (self.weights.len() / self.row_bytes) as u64;
        if indices.len().checked_mul(self.row_bytes) != Some(output.len())
            || indices.iter().any(|&index| index >= row_count)
        {
            return Err("Invalid embedding row index or output size".into());
        }
        for (&index, row) in indices.iter().zip(output.chunks_exact_mut(self.row_bytes)) {
            let start = index as usize * self.row_bytes;
            row.copy_from_slice(&self.weights[start..start + self.row_bytes]);
        }
        Ok(())
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_files_keep_bits_and_reject_partial_or_duplicate_writes() {
        let path = std::env::temp_dir().join(format!("specferry-tensor-{}", std::process::id()));
        let values = [0_f32, -0.0, 2.5];
        write_words(&path, &values, f32::to_le_bytes).unwrap();
        assert!(save_results(&path, b"").is_err());
        assert_eq!(read_words(&path).unwrap(), [0, 0, 0, 0x8000, 0, 0x4020]);
        let restored = read_f32(&path).unwrap();
        assert_eq!(restored[1].to_bits(), (-0.0_f32).to_bits());
        fs::remove_file(&path).unwrap();
        save_results(&path, &[0, 1, 2]).unwrap();
        assert!(read_f32(&path).is_err());
        assert!(read_words(&path).is_err());
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn gathers_bf16_rows_without_changing_bits() {
        let table = Bf16Table::new(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 2).unwrap();
        let mut result = [0; 12];
        table.gather(&[2, 0, 2], &mut result).unwrap();
        assert_eq!(result, [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11]);
        assert!(table.gather(&[3, 0, 2], &mut result).is_err());
    }
}
