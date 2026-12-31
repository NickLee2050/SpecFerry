//! Read only the protocol-2 tensor descriptors used by the retained OPT checkpoint.
//! No pickle interpreter, Python imports or extraction of archive paths.
use crate::deploy::weights::Entry;
use specferry_inference::Result;
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};
use zip::{CompressionMethod, ZipArchive};

pub const SOURCE: &str = "pytorch_model.bin";
pub const CHECKPOINT_BYTES: u64 = 662_513_657;

struct Descriptors<'a> {
  bytes: &'a [u8],
  next: u32,
}

impl<'a> Descriptors<'a> {
  fn take(&mut self, count: usize) -> Result<&'a [u8]> {
    let (head, tail) = self
      .bytes
      .split_at_checked(count)
      .ok_or("Truncated OPT descriptor")?;
    self.bytes = tail;
    Ok(head)
  }

  fn expect(&mut self, expected: &[u8]) -> Result<()> {
    if self.take(expected.len())? != expected {
      return Err("Unexpected opcode or value in OPT tensor descriptor".into());
    }
    Ok(())
  }

  fn word(&mut self) -> Result<u32> {
    Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
  }

  fn memo(&mut self) -> Result<()> {
    let index = match self.take(1)? {
      b"q" => u32::from(self.take(1)?[0]),
      b"r" => self.word()?,
      _ => return Err("Expected a tensor descriptor memo entry".into()),
    };
    if index != self.next {
      return Err("Unexpected OPT tensor memo index".into());
    }
    self.next += 1;
    Ok(())
  }

  // The first record defines the five shared literals. Later records refer
  // to their fixed memo slots. Never resolve or invoke the named constructors.
  fn literal(&mut self, slot: u8, value: &[u8]) -> Result<()> {
    if self.next == u32::from(slot) {
      self.expect(value)?;
      self.memo()
    } else {
      self.expect(&[b'h', slot])
    }
  }

  fn string(&mut self) -> Result<&'a str> {
    self.expect(b"X")?;
    let length = self.word()?;
    let value = std::str::from_utf8(self.take(length as usize)?)?;
    self.memo()?;
    Ok(value)
  }

  fn integer(&mut self, expected: u32) -> Result<()> {
    let n = match self.take(1)? {
      b"K" => u32::from(self.take(1)?[0]),
      b"M" => u32::from(u16::from_le_bytes(self.take(2)?.try_into()?)),
      b"J" => self.word()?,
      _ => return Err("Expected a nonnegative OPT tensor dimension".into()),
    };
    if n != expected {
      return Err("Unexpected OPT storage size, offset, shape or stride".into());
    }
    Ok(())
  }

  fn tuple(&mut self, expected: &[u32]) -> Result<()> {
    for &n in expected {
      self.integer(n)?;
    }
    self.expect(&[0x84 + expected.len() as u8])?;
    self.memo()
  }

  fn tensor(&mut self, index: usize, shape: &[u32]) -> Result<()> {
    self.literal(2, b"ctorch._utils\n_rebuild_tensor_v2\n")?;
    self.expect(b"((")?;
    self.literal(3, b"X\x07\0\0\0storage")?;
    self.literal(4, b"ctorch\nHalfStorage\n")?;
    if self.string()? != index.to_string() {
      return Err("Expected one independent FP16 storage per OPT tensor".into());
    }
    self.literal(6, b"X\x03\0\0\0cpu")?;
    self.integer(shape.iter().product())?;
    self.expect(b"t")?;
    self.memo()?;
    self.expect(b"Q")?;
    self.integer(0)?;
    self.tuple(shape)?;
    match shape {
      [_] => self.tuple(&[1])?,
      [_, stride] => self.tuple(&[*stride, 1])?,
      _ => return Err("Unsupported OPT tensor rank".into()),
    }
    self.expect(b"\x89")?;
    self.literal(10, b"ccollections\nOrderedDict\n")?;
    for op in [b")R".as_slice(), b"t", b"R"] {
      self.expect(op)?;
      self.memo()?;
    }
    Ok(())
  }
}

pub fn inventory(root: &Path, mut expected: BTreeMap<String, Vec<u32>>) -> Result<Vec<Entry>> {
  let source = root.join(SOURCE);
  let meta = source.symlink_metadata()?;
  if !meta.is_file() || meta.len() != CHECKPOINT_BYTES {
    return Err("Expected the original local OPT-350M checkpoint length".into());
  }
  let mut archive = ZipArchive::new(File::open(source)?)?;
  if archive.len() != expected.len() + 2 || archive.has_overlapping_files()? {
    return Err("Unexpected OPT archive inventory or overlapping members".into());
  }
  let mut descriptor = Vec::new();
  let mut ranges = BTreeMap::new();
  let mut version = Vec::new();
  for i in 0..archive.len() {
    let mut member = archive.by_index(i)?;
    if member.compression() != CompressionMethod::Stored
      || member.encrypted()
      || !member.is_file()
      || member.size() != member.compressed_size()
    {
      return Err("OPT checkpoint requires uncompressed, regular ZIP members".into());
    }
    match member.name() {
      "archive/version" if member.size() == 2 => {
        member.read_to_end(&mut version)?;
      }
      "archive/data.pkl" if member.size() <= 1024 * 1024 => {
        member.read_to_end(&mut descriptor)?;
      }
      name => {
        let key = name
          .strip_prefix("archive/data/")
          .ok_or("Unexpected OPT archive member")?;
        let start = member.data_start();
        let end = start
          .checked_add(member.size())
          .ok_or("OPT ZIP member size overflow")?;
        if end > CHECKPOINT_BYTES || ranges.insert(key.to_owned(), [start, end]).is_some() {
          return Err("Duplicate or out-of-range OPT storage".into());
        }
      }
    }
  }
  if version != b"3\n" || ranges.len() != expected.len() {
    return Err("Unexpected OPT storage version or count".into());
  }
  let mut fields = Descriptors {
    bytes: &descriptor,
    next: 0,
  };
  fields.expect(b"\x80\x02}")?;
  fields.memo()?;
  fields.expect(b"(")?;
  let mut entries = Vec::with_capacity(expected.len());
  for i in 0..expected.len() {
    let name = fields.string()?;
    let shape = expected
      .remove(name)
      .ok_or_else(|| format!("Unexpected OPT tensor {name}"))?;
    fields
      .tensor(i, &shape)
      .map_err(|e| format!("{name}: {e}"))?;
    let [start, end] = ranges.remove(&i.to_string()).ok_or("Missing OPT storage")?;
    if end - start != 2 * shape.iter().copied().map(u64::from).product::<u64>() {
      return Err(format!("Invalid FP16 storage length for {name}").into());
    }
    entries.push(Entry {
      text_name: name.to_owned(),
      source_name: name.to_owned(),
      file: SOURCE.into(),
      shape,
      dtype: "F16".into(),
      target_dtype: "F16".into(),
      data_offsets: [start, end],
    });
  }
  fields.expect(b"u.")?;
  if !fields.bytes.is_empty() {
    return Err("Trailing OPT tensor descriptors".into());
  }
  Ok(entries)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn reject_unexpected_pickle_globals_and_strides() {
    let mut d = Descriptors {
      bytes: b"cos\nsystem\n",
      next: 2,
    };
    assert!(d.tensor(0, &[2, 3]).is_err());
    let mut d = Descriptors {
      bytes: b"K\x02K\x01\x86q\x00",
      next: 0,
    };
    assert!(d.tuple(&[3, 1]).is_err());
    let mut d = Descriptors {
      bytes: b"X\xff\xff\xff\xff",
      next: 0,
    };
    assert!(d.string().is_err());
  }
}
