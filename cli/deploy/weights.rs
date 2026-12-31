//! One index, one export ID and disjoint writes to the packed weight file.
use crate::common::{child, Report};
use rayon::prelude::*;
use safetensors::tensor::Metadata;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{parse_json, read_json, valid_id},
  fp16, Result,
};
use std::{
  collections::{BTreeMap, HashSet},
  fs::{self, File},
  io::{Read, Write},
  os::unix::fs::FileExt,
  path::Path,
};

const CHUNK: usize = 2 * 1024 * 1024;
const ALIGN: u64 = 64;
const FORMAT: &str = "specferry-np101-weights-v2";

#[derive(Clone, Debug)]
pub struct Entry {
  pub text_name: String,
  pub source_name: String,
  pub file: String,
  pub dtype: String,
  pub target_dtype: String,
  pub shape: Vec<u32>,
  pub data_offsets: [u64; 2],
}

pub(crate) fn header(file: &mut File) -> Result<(u64, Metadata)> {
  let mut len = [0; 8];
  file.read_exact(&mut len)?;
  let len = u64::from_le_bytes(len);
  let bytes = file.metadata()?.len();
  if !(2..=100_000_000).contains(&len) || len + 8 > bytes {
    return Err("Invalid safetensors header".into());
  }
  let mut buf = vec![0; len as usize];
  file.read_exact(&mut buf)?;
  let meta: Metadata = serde_json::from_value(parse_json(&buf)?)?;
  if bytes - (len + 8) != meta.data_len() as u64 {
    return Err("Safetensors payload length mismatch".into());
  }
  Ok((len + 8, meta))
}

pub fn inventory(root: &Path) -> Result<Vec<Entry>> {
  let root = root.canonicalize()?;
  let index = root.join("model.safetensors.index.json");
  let mappings: BTreeMap<String, String> = if index.try_exists()? {
    serde_json::from_value(read_json(&index)?["weight_map"].take())?
  } else {
    BTreeMap::new()
  };
  let files = if mappings.is_empty() {
    vec!["model.safetensors".to_string()]
  } else {
    let mut files: Vec<_> = mappings.values().cloned().collect();
    files.sort();
    files.dedup();
    files
  };
  let mut entries = Vec::new();
  for name in files {
    let (_, meta) = header(&mut File::open(child(&root, &name)?)?)?;
    for key in meta.offset_keys() {
      let info = meta.info(&key).ok_or("Missing tensor in metadata")?;
      if !mappings.is_empty() && mappings.get(&key) != Some(&name) {
        return Err(format!("Incorrect shard for {key}").into());
      }
      let dtype = format!("{:?}", info.dtype);
      let target_dtype = if dtype == "BF16" {
        "F16".into()
      } else {
        dtype.clone()
      };
      entries.push(Entry {
        text_name: key.clone(),
        source_name: key,
        file: name.clone(),
        dtype,
        target_dtype,
        shape: info
          .shape
          .iter()
          .map(|d| u32::try_from(*d))
          .collect::<std::result::Result<_, _>>()?,
        data_offsets: [info.data_offsets.0 as u64, info.data_offsets.1 as u64],
      });
    }
  }
  if entries.is_empty() || (!mappings.is_empty() && mappings.len() != entries.len()) {
    return Err("Incomplete checkpoint tensor inventory".into());
  }
  Ok(entries)
}

fn size(shape: &[u32], dtype: &str) -> Result<u64> {
  let width: u64 = match dtype {
    "F16" => 2,
    "F32" => 4,
    _ => return Err("invalid export dtype".into()),
  };
  if shape.is_empty() || shape.len() > 8 || shape.contains(&0) {
    return Err("invalid export tensor shape".into());
  }
  shape
    .iter()
    .try_fold(width, |n, &d| n.checked_mul(u64::from(d)))
    .ok_or_else(|| "tensor size overflow".into())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bf16_wide(data: &mut [u8]) -> usize {
  use std::arch::x86_64::*;
  let mut n = 0;
  for chunk in data.chunks_exact_mut(32) {
    // A BF16 word is the high half of a float32. Widen before the in-place store.
    let words = _mm256_loadu_si256(chunk.as_ptr().cast());
    let full = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(words)));
    let half = _mm512_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(full);
    _mm256_storeu_si256(chunk.as_mut_ptr().cast(), half);
    n += 32;
  }
  n
}

fn convert(data: &mut [u8], source: &str) -> Result<()> {
  match source {
    "F32"
      if data.len() % 4 == 0
        && data
          .chunks_exact(4)
          .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()) =>
    {
      return Ok(())
    }
    "BF16" if data.len() % 2 == 0 => {
      #[cfg(target_arch = "x86_64")]
      let start = if is_x86_feature_detected!("avx512f") {
        unsafe { bf16_wide(data) }
      } else {
        0
      };
      #[cfg(not(target_arch = "x86_64"))]
      let start = 0;
      for pair in data[start..].chunks_exact_mut(2) {
        let bf = half::bf16::from_le_bytes([pair[0], pair[1]]);
        pair.copy_from_slice(&half::f16::from_f32(bf.to_f32()).to_le_bytes());
      }
    }
    "F16" => (),
    _ => return Err("Invalid or nonfinite source weights".into()),
  }
  if !fp16::finite_fp16(data) {
    return Err("Nonfinite weights or FP16 overflow".into());
  }
  Ok(())
}

fn blocks(shape: &[u32], bytes: u64, offset: u64, rows: u32) -> Vec<Value> {
  let stride = bytes / u64::from(shape[0]);
  (0..shape[0])
    .step_by(rows as usize)
    .map(|first| {
      let n = rows.min(shape[0] - first);
      json!({"first_row":first,"rows":n,"offset":offset+u64::from(first)*stride,
      "bytes":u64::from(n)*stride})
    })
    .collect()
}

fn index_line(name: &str, dtype: &str, shape: &[u32], offset: u64, bytes: u64) -> String {
  let dims = shape
    .iter()
    .rev()
    .map(u32::to_string)
    .collect::<Vec<_>>()
    .join(",");
  format!("{name} {dtype} {dims} {offset} {bytes}\n")
}

pub fn build(
  staging: &Path,
  root: &Path,
  entries: &[Entry],
  block: u32,
  metadata: Value,
) -> Result<Value> {
  write(staging, root, entries, block, metadata, false)
}

pub fn build_raw(
  staging: &Path,
  root: &Path,
  entries: &[Entry],
  block: u32,
  metadata: Value,
) -> Result<Value> {
  write(staging, root, entries, block, metadata, true)
}

fn write(
  staging: &Path,
  root: &Path,
  entries: &[Entry],
  block: u32,
  mut meta: Value,
  raw: bool,
) -> Result<Value> {
  if entries.is_empty() || block == 0 || !meta.is_object() {
    return Err("Invalid weight pack options".into());
  }
  let root = root.canonicalize()?;
  let mut sources = BTreeMap::new();
  let mut names = HashSet::new();
  let mut offsets = Vec::new();
  let mut tensors = Vec::new();
  let mut end = 0u64;
  // This is an independent publication identifier, not derived from file contents.
  let id = super::np101::publication_id()?;
  let mut index = format!("specferry-np101-weights 2 {id}\n");
  for e in entries {
    if !names.insert(&e.text_name)
      || e.text_name.is_empty()
      || e.text_name.contains(char::is_whitespace)
      || !matches!(
        (e.dtype.as_str(), e.target_dtype.as_str()),
        ("BF16" | "F16", "F16") | ("F32", "F32")
      )
    {
      return Err(format!("Invalid tensor name or precision: {}", e.text_name).into());
    }
    if !sources.contains_key(&e.file) {
      let mut file = File::open(child(&root, &e.file)?)?;
      let (base, info) = if raw {
        (0, None)
      } else {
        let (n, meta) = header(&mut file)?;
        (n, Some(meta))
      };
      sources.insert(e.file.clone(), (file, base, info));
    }
    let (source, base, info) = &sources[&e.file];
    let [start, stop] = e.data_offsets;
    let bytes = size(&e.shape, &e.target_dtype)?;
    if stop.checked_sub(start) != Some(bytes)
      || base
        .checked_add(stop)
        .is_none_or(|n| n > source.metadata().map(|m| m.len()).unwrap_or(0))
    {
      return Err(format!("Invalid source range for {}", e.text_name).into());
    }
    if let Some(info) = info {
      let tensor = info.info(&e.source_name).ok_or("Missing source tensor")?;
      if tensor.data_offsets != (start as usize, stop as usize)
        || format!("{:?}", tensor.dtype) != e.dtype
        || !tensor
          .shape
          .iter()
          .copied()
          .eq(e.shape.iter().map(|d| *d as usize))
      {
        return Err(format!("Source metadata changed for {}", e.text_name).into());
      }
    }
    let offset = end
      .checked_next_multiple_of(ALIGN)
      .ok_or("Weight offset overflow")?;
    end = offset.checked_add(bytes).ok_or("Weight size overflow")?;
    index.push_str(&index_line(
      &e.text_name,
      &e.target_dtype,
      &e.shape,
      offset,
      bytes,
    ));
    let mut row = json!({"name":e.text_name,"source_name":e.source_name,"source_file":e.file,
      "source_dtype":e.dtype,"source_data_offsets":e.data_offsets,"dtype":e.target_dtype,
      "shape":e.shape,"sdk_shape":e.shape.iter().rev().collect::<Vec<_>>(),"offset":offset,
      "bytes":bytes,"layout":"row_major_source_axes","transformed":e.dtype!=e.target_dtype});
    if e.shape.len() == 2 {
      row["row_blocks"] = json!(blocks(&e.shape, bytes, offset, block));
    }
    tensors.push(row);
    for i in (0..bytes).step_by(CHUNK) {
      offsets.push((
        e,
        base + start + i,
        offset + i,
        (bytes - i).min(CHUNK as u64) as usize,
      ));
    }
  }
  let output = File::create_new(staging.join("weights.bin"))?;
  output.set_len(end)?;
  // Per-worker scratch and positional I/O keep writes disjoint even for very large tables.
  offsets.par_iter().try_for_each_init(
    || vec![0u8; CHUNK],
    |buffer, &(e, src, dst, len)| -> std::result::Result<(), String> {
      let mut copy = || -> Result<()> {
        let part = &mut buffer[..len];
        sources[&e.file].0.read_exact_at(part, src)?;
        convert(part, &e.dtype)?;
        output.write_all_at(part, dst)?;
        Ok(())
      };
      copy().map_err(|error| format!("{}: {error}", e.text_name))
    },
  )?;
  output.sync_all()?;
  File::create_new(staging.join("weights.index"))?.write_all(index.as_bytes())?;
  meta["format"] = json!(FORMAT);
  meta["pack_id"] = json!(id);
  meta["status"] = json!("complete");
  meta["files"] = json!({"weights.index":{"bytes":index.len()},"weights.bin":{"bytes":end}});
  meta["tensors"] = Value::Array(tensors);
  let manifest = File::create_new(staging.join("deployment-manifest.json"))?;
  serde_json::to_writer_pretty(&manifest, &meta)?;
  manifest.sync_all()?;
  verify(staging)?;
  Ok(meta)
}

fn validate_blocks(t: &Value, rows: u32, size: u64, offset: u64) -> Result<()> {
  let stride = size / u64::from(rows);
  let mut next = 0;
  for b in t["row_blocks"].as_array().ok_or("missing row blocks")? {
    let count = b["rows"]
      .as_u64()
      .filter(|&n| n > 0 && n <= u64::from(rows) - next)
      .ok_or("invalid row block size")?;
    if b["first_row"] != next
      || b["offset"] != offset + next * stride
      || b["bytes"] != count * stride
    {
      return Err("invalid or overlapping weight row block".into());
    }
    next += count;
  }
  if next != u64::from(rows) {
    return Err("weight row blocks do not cover every row".into());
  }
  Ok(())
}

pub fn verify(dir: &Path) -> Result<Report> {
  let root = dir.canonicalize()?;
  let manifest = read_json(&child(&root, "deployment-manifest.json")?)?;
  let id = manifest["pack_id"]
    .as_str()
    .filter(|s| valid_id(s))
    .ok_or("Invalid pack ID")?;
  if manifest["format"] != FORMAT || manifest["status"] != "complete" {
    return Err("Invalid weight manifest".into());
  }
  let mut index = format!("specferry-np101-weights 2 {id}\n");
  let mut names = HashSet::new();
  let mut end = 0u64;
  for tensor in manifest["tensors"].as_array().ok_or("Missing tensors")? {
    let name = tensor["name"].as_str().ok_or("Missing name")?;
    let dtype = tensor["dtype"].as_str().ok_or("Missing dtype")?;
    let shape: Vec<u32> = serde_json::from_value(tensor["shape"].clone())?;
    let sdk: Vec<_> = shape.iter().rev().copied().collect();
    let bytes = size(&shape, dtype)?;
    let offset = end
      .checked_next_multiple_of(ALIGN)
      .ok_or("Weight offset overflow")?;
    if name.is_empty()
      || name.contains(char::is_whitespace)
      || !names.insert(name)
      || tensor["bytes"] != bytes
      || tensor["offset"] != offset
      || tensor["sdk_shape"] != json!(sdk)
    {
      return Err("Duplicate tensor, invalid shape, offset, or byte count".into());
    }
    end = offset.checked_add(bytes).ok_or("Tensor range overflow")?;
    if shape.len() == 2 {
      validate_blocks(tensor, shape[0], bytes, offset)?;
    }
    index.push_str(&index_line(name, dtype, &shape, offset, bytes));
  }
  let expected = json!({"weights.bin":{"bytes":end},"weights.index":{"bytes":index.len()}});
  if names.is_empty()
    || fs::metadata(child(&root, "weights.bin")?)?.len() != end
    || fs::read_to_string(child(&root, "weights.index")?)? != index
    || manifest["files"] != expected
  {
    return Err("Deployment weight index, manifest or file length mismatch".into());
  }
  if let Some(aliases) = manifest.get("aliases") {
    for (alias, target) in aliases.as_object().ok_or("Invalid aliases")? {
      if alias.is_empty()
        || names.contains(alias.as_str())
        || !names.contains(target.as_str().ok_or("Invalid alias")?)
      {
        return Err("Invalid tensor alias".into());
      }
    }
  }
  let mut report = Report::new(&["status", "tensors", "bytes"]);
  report
    .rows
    .push(json!({"status":"verified","tensors":names.len(),"bytes":end,"pack_id":id}));
  Ok(report)
}

#[test]
fn conversion_matches_scalar_including_tail_and_overflow() -> Result<()> {
  let samples: Vec<_> = (0..=u16::MAX)
    .filter(|v| half::f16::from_f32(f32::from_bits(u32::from(*v) << 16)).is_finite())
    .chain([0, 0x8000, 0x3f00])
    .collect();
  let mut actual = samples
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect::<Vec<_>>();
  convert(&mut actual, "BF16")?;
  for (bytes, src) in actual.chunks_exact(2).zip(samples) {
    assert_eq!(
      bytes,
      fp16::from_float(f32::from_bits(u32::from(src) << 16)).to_le_bytes()
    );
  }
  assert!(convert(&mut [128, 127], "BF16").is_err());
  Ok(())
}

#[test]
fn weight_index_tracks_offsets_identity_and_file_length() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let p = tmp.path();
  fs::write(p.join("a.raw"), [128, 63, 0, 128, 0, 0, 128, 63])?;
  let tensor = |name: &str, src: &str, shape: Vec<u32>, start| Entry {
    text_name: name.into(),
    source_name: name.into(),
    file: "a.raw".into(),
    dtype: src.into(),
    target_dtype: if src == "BF16" { "F16" } else { src }.into(),
    shape,
    data_offsets: [start, start + 4],
  };
  let entries = [
    tensor("a", "BF16", vec![2, 1], 0),
    tensor("b", "F32", vec![1], 4),
  ];
  let m = build_raw(p, p, &entries, 1, json!({"aliases":{"tied":"a"}}))?;
  assert_eq!(m["tensors"][0]["row_blocks"][1]["offset"], 2);
  assert_eq!(m["tensors"][1]["offset"], 64);
  let mut expected = vec![0, 60, 0, 128];
  expected.resize(64, 0);
  expected.extend([0, 0, 128, 63]);
  assert_eq!(fs::read(p.join("weights.bin"))?, expected);
  fs::write(p.join("weights.bin"), &expected[..67])?;
  assert!(verify(p).is_err());
  Ok(())
}
