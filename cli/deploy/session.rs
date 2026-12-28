//! Stage local Session segments. Preserve native blocked rotary order
//! and split each weight stream at the exact boundaries used by the board loader.
use serde_json::{json, Value};
use specferry_inference::Result;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

fn copy_range(file: &mut File, bytes: u64, dest: &Path) -> Result<()> {
  let mut output = File::create_new(dest)?;
  if io::copy(&mut file.take(bytes), &mut output)? != bytes {
    return Err(format!("Truncated data for {}", dest.display()).into());
  }
  Ok(())
}

const GEMMA: &[(&str, u64)] = &[("_0", 256), ("_1", 512)];
const QWEN: &[(&str, u64)] = &[("", 64)];

fn rotary(source: &Path, dest: &Path, capacity: u64, tables: &[(&str, u64)]) -> Result<()> {
  let mut file = File::open(source)?;
  let mut length = [0; 8];
  file.read_exact(&mut length)?;
  let header = u64::from_le_bytes(length);
  let size = file.metadata()?.len();
  if header > 100_000_000 || header > size.saturating_sub(8) {
    return Err("Invalid safetensors header length".into());
  }
  let mut bytes = vec![0; header as usize];
  file.read_exact(&mut bytes)?;
  let entries: Value = serde_json::from_slice(&bytes)?;
  let mut ranges = Vec::new();
  for (name, entry) in entries.as_object().ok_or("Invalid safetensors header")? {
    if name == "__metadata__" {
      continue;
    }
    let offsets = entry["data_offsets"]
      .as_array()
      .ok_or("Missing tensor offsets")?;
    let [start, end] = offsets.as_slice() else {
      return Err("Invalid tensor offsets".into());
    };
    let start = start.as_u64().ok_or("Invalid tensor offset")?;
    let end = end.as_u64().ok_or("Invalid tensor offset")?;
    if start > end || end > size - header - 8 {
      return Err("Invalid tensor range".into());
    }
    ranges.push((start, end));
  }
  ranges.sort_unstable();
  let mut cursor = 0;
  for (start, end) in ranges {
    if start != cursor {
      return Err("Overlapping or non-contiguous tensor data".into());
    }
    cursor = end;
  }
  if cursor != size - header - 8 {
    return Err("Unaccounted tensor data".into());
  }
  for kind in ["cos", "sin"] {
    for &(suffix, width) in tables {
      let name = format!("rope_{kind}_cache{suffix}");
      let entry = &entries[&name];
      let offsets = &entry["data_offsets"];
      let len = capacity * width * 2;
      let offset = offsets[0]
        .as_u64()
        .ok_or_else(|| format!("Missing rotary input {name}"))?;
      if entry["dtype"] != "F16"
        || entry["shape"] != json!([1, width / 16, 1, capacity, 16])
        || offsets[1].as_u64() != offset.checked_add(len)
      {
        return Err(format!("Incompatible rotary input {name}").into());
      }
      file.seek(SeekFrom::Start(8 + header + offset))?;
      copy_range(&mut file, len, &dest.join(format!("{name}.f16")))?;
    }
  }
  Ok(())
}

fn segment(
  model: &Path,
  dest: &Path,
  capacity: u64,
  part_size: u64,
  tables: &[(&str, u64)],
) -> Result<(u64, u64)> {
  let mut input = File::open(model)?;
  let mut magic = [0; 4];
  input.read_exact(&mut magic)?;
  let model_size = input.metadata()?.len();
  let mut weights = File::open(model.with_extension("weight"))?;
  let total = weights.metadata()?.len();
  if &magic != b"RKNX" || model_size >= 1 << 30 || !(1..5 << 30).contains(&total) {
    return Err(format!("Invalid Session segment {}", model.display()).into());
  }
  fs::create_dir(dest)?;
  if fs::copy(model, dest.join("model.rknn"))? != model_size {
    return Err("Model size changed".into());
  }
  rotary(&model.with_extension("safetensors"), dest, capacity, tables)?;
  for n in 0..total.div_ceil(part_size) {
    let bytes = (total - n * part_size).min(part_size);
    copy_range(&mut weights, bytes, &dest.join(format!("weights-{n}")))?;
  }
  Ok((model_size, total))
}

pub(super) fn pack_local(
  source: &Path,
  front: &Path,
  tail: Option<&Path>,
  dest: &Path,
) -> Result<()> {
  let e4b_tables = || {
    vec![
      ("gemma-4-e4b-it", 262144 * 2560 * 2u64),
      ("gemma-4-e4b-it_per_layer_inputs", 262144 * 42 * 256 * 2u64),
    ]
  };
  let (family, tables, segments, embeddings) =
    match (front.file_name().and_then(|s| s.to_str()), tail) {
      (Some("gemma-4-e4b-it.rknn"), None) => ("gemma4-e4b", GEMMA, vec![front], e4b_tables()),
      (Some("gemma-4-e4b-it_seg0.rknn"), Some(last))
        if last.ends_with("gemma-4-e4b-it_seg1.rknn") =>
      {
        ("gemma4-e4b", GEMMA, vec![front, last], e4b_tables())
      }
      (Some("Qwen3.5-9B-llm_seg0.rknn"), Some(last))
        if last.ends_with("Qwen3.5-9B-llm_seg1.rknn") =>
      {
        (
          "qwen35-9b",
          QWEN,
          vec![front, last],
          vec![("Qwen3.5-9B-llm", 248320 * 4096 * 2u64)],
        )
      }
      _ => return Err("Expected Gemma4-E4B or Qwen3.5-9B Session files in order".into()),
    };
  let layout = if family == "gemma4-e4b" && segments.len() == 2 {
    "2seg-"
  } else {
    ""
  };
  let mut lines = format!("specferry-{family}-c2048-{layout}m128-session-v1\n");
  for (i, model) in segments.into_iter().enumerate() {
    let (len, total) = segment(
      model,
      &dest.join(format!("seg{i}")),
      2048,
      512 << 20,
      tables,
    )?;
    lines.push_str(&format!("seg{i}\t{len}\t{total}\n"));
  }
  for (stem, expected) in embeddings {
    let name = format!("{stem}.embed.bin");
    let path = source.join(&name);
    if path.metadata()?.len() != expected || fs::copy(&path, dest.join(&name))? != expected {
      return Err(format!("Invalid embedding table {name}").into());
    }
  }
  fs::write(dest.join("session.tsv"), lines)?;
  Ok(())
}

pub(super) fn pack(
  embedding: &Path,
  segments: &[PathBuf],
  capacity: u64,
  precision: Option<&str>,
  dest: &Path,
) -> Result<()> {
  let (family, precision, width, stem) = match (segments.len(), capacity, precision) {
    (2, 1024 | 2048, None | Some("w4a16")) => ("12b", "w4a16", 3840u64, "gemma-4-12b-it"),
    (3, 2048, Some("w4a16")) => ("12b", "w4a16-3seg", 3840, "gemma-4-12b-it"),
    (3, 2048, Some("w6a16")) => ("12b", "w6a16", 3840, "gemma-4-12b-it"),
    (3, 2048, Some("w8a16")) => ("12b", "w8a16-3seg", 3840, "gemma-4-12b-it"),
    (4, 2048, None | Some("w6a16")) => ("14b", "w6a16", 2816, "gemma-4-14b"),
    _ => return Err("Invalid capacity or precision (three segments require --precision)".into()),
  };
  let embedding_bytes = 262144 * width * 2;
  if embedding.metadata()?.len() != embedding_bytes {
    return Err("Invalid embedding table size".into());
  }
  let mut lines = format!("specferry-gemma4-{family}-c{capacity}-{precision}-m128-session-v1\n");
  for (i, model) in segments.iter().enumerate() {
    if !model
      .as_os_str()
      .as_encoded_bytes()
      .ends_with(format!("_seg{i}.rknn").as_bytes())
    {
      return Err(format!("Expected stage {i} model, got {}", model.display()).into());
    }
    let (len, total) = segment(
      model,
      &dest.join(format!("seg{i}")),
      capacity,
      512 << 20,
      GEMMA,
    )?;
    lines.push_str(&format!("seg{i}\t{len}\t{total}\n"));
  }
  if fs::copy(embedding, dest.join(format!("{stem}.embed.bin")))? != embedding_bytes {
    return Err("Embedding size changed".into());
  }
  fs::write(dest.join("session.tsv"), lines)?;
  Ok(())
}

#[test]
fn segment_preserves_block_order_and_rejects_reinterpreted_shapes() -> Result<()> {
  let root = std::env::temp_dir().join(format!("gemma-stage-{}", std::process::id()));
  fs::create_dir(&root)?;
  let model = root.join("text_seg0.rknn");
  fs::write(&model, b"RKNXtest")?;
  fs::write(model.with_extension("weight"), b"123456789")?;
  let mut header = json!({"__metadata__":{"stage":"0"}});
  let mut data = Vec::new();
  let mut tables = Vec::new();
  for (index, width) in [256, 512].into_iter().enumerate() {
    for kind in ["sin", "cos"] {
      let name = format!("rope_{kind}_cache_{index}");
      let start = data.len();
      let table: Vec<_> = (0..6 * width)
        .map(|n| ((n + tables.len()) % 251) as u8)
        .collect();
      data.extend_from_slice(&table);
      header[&name] =
        json!({"dtype":"F16","shape":[1,width/16,1,3,16],"data_offsets":[start,data.len()]});
      tables.push((name, table));
    }
  }
  let source = model.with_extension("safetensors");
  let save = |header: &Value| {
    let bytes = header.to_string().into_bytes();
    fs::write(
      &source,
      [(bytes.len() as u64).to_le_bytes().as_slice(), &bytes, &data].concat(),
    )
  };
  save(&header)?;
  let dest = root.join("seg0");
  assert_eq!(segment(&model, &dest, 3, 7, GEMMA)?, (8, 9));
  assert_eq!(fs::read(dest.join("weights-0"))?, b"1234567");
  assert_eq!(fs::read(dest.join("weights-1"))?, b"89");
  for (name, table) in tables {
    assert_eq!(fs::read(dest.join(format!("{name}.f16")))?, table);
  }
  header["rope_cos_cache_0"]["shape"] = json!([1, 3, 256]);
  save(&header)?;
  assert!(rotary(&source, &dest, 3, GEMMA)
    .unwrap_err()
    .to_string()
    .contains("rope_cos_cache_0"));
  fs::remove_dir_all(root)?;
  Ok(())
}
