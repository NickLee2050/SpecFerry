//! Stage Session segments in the exact layouts read by the RK1828 loaders.
use safetensors::Dtype;
use serde_json::json;
use specferry_inference::Result;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const PART: u64 = 512 << 20;
const GEMMA: &[(&str, u64)] = &[("_0", 256), ("_1", 512)];
const QWEN: &[(&str, u64)] = &[("", 64)];
const E4B: &[(&str, u64)] = &[
  ("gemma-4-e4b-it", 262144 * 2560 * 2),
  ("gemma-4-e4b-it_per_layer_inputs", 262144 * 42 * 256 * 2),
];
const QWEN9: &[(&str, u64)] = &[("Qwen3.5-9B-llm", 248320 * 4096 * 2)];

fn regular(path: &Path) -> Result<File> {
  let file = File::options()
    .read(true)
    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
    .open(path)
    .map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
  if !file.metadata()?.is_file() {
    return Err(format!("Expected a regular Session file: {}", path.display()).into());
  }
  Ok(file)
}

fn check_model(file: &mut File, name: &Path) -> Result<u64> {
  let mut magic = [0; 4];
  file.read_exact(&mut magic)?;
  let len = file.metadata()?.len();
  if &magic != b"RKNX" || !(5..1 << 30).contains(&len) {
    return Err(format!("Invalid Session model {}", name.display()).into());
  }
  file.rewind()?;
  Ok(len)
}

fn copy_range(file: &mut File, bytes: u64, dest: &Path) -> Result<()> {
  let mut output = File::create_new(dest)?;
  if io::copy(&mut file.take(bytes), &mut output)? != bytes {
    return Err(format!("Truncated data for {}", dest.display()).into());
  }
  Ok(())
}

fn split(file: &mut File, total: u64, part_size: u64, dest: &Path, prefix: &str) -> Result<()> {
  if !(1..5 << 30).contains(&total) || file.metadata()?.len() != total {
    return Err(format!("Wrong Session weight length for {prefix}").into());
  }
  for n in 0..total.div_ceil(part_size) {
    let bytes = (total - n * part_size).min(part_size);
    copy_range(file, bytes, &dest.join(format!("{prefix}-{n}")))?;
  }
  if file.metadata()?.len() != total {
    return Err("Session weight length changed during staging".into());
  }
  Ok(())
}

fn rotary(file: &mut File, dest: &Path, capacity: u64, tables: &[(&str, u64)]) -> Result<()> {
  let (base, header) = super::weights::header(file)?;
  for kind in ["cos", "sin"] {
    for &(suffix, width) in tables {
      let name = format!("rope_{kind}_cache{suffix}");
      let info = header
        .info(&name)
        .ok_or_else(|| format!("Missing rotary input {name}"))?;
      let (start, end) = info.data_offsets;
      let len = capacity * width * 2;
      if info.dtype != Dtype::F16
        || info.shape != [1, (width / 16) as usize, 1, capacity as usize, 16]
        || end.checked_sub(start) != Some(len as usize)
      {
        return Err(format!("Incompatible rotary input {name}").into());
      }
      file.seek(SeekFrom::Start(base + start as u64))?;
      copy_range(file, len, &dest.join(format!("{name}.f16")))?;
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
  let mut input = regular(model)?;
  let model_size = check_model(&mut input, model)?;
  let mut weights = regular(&model.with_extension("weight"))?;
  let total = weights.metadata()?.len();
  let mut positions = regular(&model.with_extension("safetensors"))?;
  fs::create_dir(dest)?;
  copy_range(&mut input, model_size, &dest.join("model.rknn"))?;
  rotary(&mut positions, dest, capacity, tables)?;
  split(&mut weights, total, part_size, dest, "weights")?;
  Ok((model_size, total))
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Vendor {
  #[value(name = "firefly-e4b")]
  FireflyE4b,
  #[value(name = "firefly-12b")]
  Firefly12b,
  #[value(name = "rknnai-9b")]
  Rknnai9b,
}

struct VendorLayout {
  repository: &'static str,
  revision: &'static str,
  capacity: u64,
  embeddings: &'static [(&'static str, u64)],
  // The Firefly 12B front model and weights use different stems.
  stages: &'static [(&'static str, &'static str, u64)],
}

impl Vendor {
  fn layout(self) -> VendorLayout {
    match self {
      Self::FireflyE4b => VendorLayout {
        repository: "t-firefly/gemma4-e4b-rknn3-rk1828",
        revision: "277a5816f549ac95b1706c845096f704e8ba88c0",
        capacity: 16384,
        embeddings: E4B,
        stages: &[(
          "llm_gemma-4-e4b-it-16384",
          "llm_gemma-4-e4b-it-16384",
          3000512512,
        )],
      },
      Self::Firefly12b => VendorLayout {
        repository: "t-firefly/gemma4-12b-rknn3-rk1828",
        revision: "a52b10b05fb4fc409b6aa4753c4fc5101a6176b0",
        capacity: 40960,
        embeddings: &[("gemma-4-12b-it", 262144 * 3840 * 2)],
        stages: &[
          (
            "gemma-4-12b-it-40960_seg0",
            "gemma-4-12b-it_seg0",
            3547235328,
          ),
          ("gemma-4-12b-it_seg1", "gemma-4-12b-it_seg1", 3617473024),
        ],
      },
      Self::Rknnai9b => VendorLayout {
        repository: "RKNNAI/RK1828-VLM-Qwen3.5-9B",
        revision: "7d500fdf1be0733076f3a1597672733d07bc3ea0",
        capacity: 57344,
        embeddings: QWEN9,
        stages: &[
          ("Qwen3.5-9B-llm_seg0", "Qwen3.5-9B-llm_seg0", 2419500544),
          ("Qwen3.5-9B-llm_seg1", "Qwen3.5-9B-llm_seg1", 2511980032),
        ],
      },
    }
  }

  pub(super) fn pack(self, source: &Path, dest: &Path) -> Result<()> {
    self.stage(source, dest, self.layout())
  }

  fn stage(self, source: &Path, dest: &Path, layout: VendorLayout) -> Result<()> {
    if !source.symlink_metadata()?.is_dir()
      || dest.canonicalize()?.starts_with(source.canonicalize()?)
    {
      return Err("Expected a separate flat vendor directory and a new package".into());
    }
    let mut sizes = std::collections::BTreeMap::new();
    let mut open = |name: &str, expected: Option<u64>| -> Result<File> {
      let file = regular(&source.join(name))?;
      let bytes = file.metadata()?.len();
      if expected.is_some_and(|n| n != bytes) {
        return Err(format!("Unexpected length for {name}: {bytes}").into());
      }
      sizes.insert(name.to_owned(), bytes);
      Ok(file)
    };
    // Check every stage and table before copying multi-gigabyte streams.
    let mut copies = Vec::new();
    let mut weights = Vec::new();
    for (i, &(model, stem, bytes)) in layout.stages.iter().enumerate() {
      let name = format!("{model}.rknn");
      let mut file = open(&name, None)?;
      let len = check_model(&mut file, Path::new(&name))?;
      copies.push((file, len, dest.join(name)));
      let file = open(&format!("{stem}.weight"), Some(bytes))?;
      let (directory, prefix, positions) = match self {
        Self::FireflyE4b => (dest.to_owned(), "weights", Some("gemma-4-e4b-it")),
        Self::Firefly12b => {
          let dir = dest.join(format!("seg{i}"));
          fs::create_dir(&dir)?;
          (dir, "weights", Some(stem))
        }
        Self::Rknnai9b => (dest.to_owned(), stem, None),
      };
      if let Some(table) = positions {
        let mut file = open(&format!("{table}.safetensors"), None)?;
        rotary(&mut file, &directory, layout.capacity, GEMMA)?;
      }
      weights.push((file, bytes, directory, prefix));
    }
    for &(stem, bytes) in layout.embeddings {
      let name = format!("{stem}.embed.bin");
      copies.push((open(&name, Some(bytes))?, bytes, dest.join(name)));
    }
    for (mut file, bytes, path) in copies {
      copy_range(&mut file, bytes, &path)?;
      if file.metadata()?.len() != bytes {
        return Err(format!("Source length changed for {}", path.display()).into());
      }
    }
    for (mut file, bytes, directory, prefix) in weights {
      split(&mut file, bytes, PART, &directory, prefix)?;
    }
    // Record the expected release and the observed sizes separately.
    let info = json!({"schema_version":1,"expected_repository":layout.repository,
      "expected_revision":layout.revision,"capacity":layout.capacity,"source_bytes":sizes,
      "weight_part_bytes":PART});
    fs::write(dest.join("vendor.json"), serde_json::to_vec_pretty(&info)?)?;
    Ok(())
  }
}

pub(super) fn pack_local(
  source: &Path,
  front: &Path,
  tail: Option<&Path>,
  dest: &Path,
) -> Result<()> {
  let (family, tables, segments, embeddings) =
    match (front.file_name().and_then(|s| s.to_str()), tail) {
      (Some("gemma-4-e4b-it.rknn"), None) => ("gemma4-e4b", GEMMA, vec![front], E4B),
      (Some("gemma-4-e4b-it_seg0.rknn"), Some(last))
        if last.ends_with("gemma-4-e4b-it_seg1.rknn") =>
      {
        ("gemma4-e4b", GEMMA, vec![front, last], E4B)
      }
      (Some("Qwen3.5-9B-llm_seg0.rknn"), Some(last))
        if last.ends_with("Qwen3.5-9B-llm_seg1.rknn") =>
      {
        ("qwen35-9b", QWEN, vec![front, last], QWEN9)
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
    let (len, total) = segment(model, &dest.join(format!("seg{i}")), 2048, PART, tables)?;
    lines.push_str(&format!("seg{i}\t{len}\t{total}\n"));
  }
  for &(stem, expected) in embeddings {
    let name = format!("{stem}.embed.bin");
    let path = source.join(&name);
    let mut table = regular(&path)?;
    if table.metadata()?.len() != expected {
      return Err(format!("Invalid embedding table {name}").into());
    }
    copy_range(&mut table, expected, &dest.join(&name))?;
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
  let mut embedding = regular(embedding)?;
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
    let (len, total) = segment(model, &dest.join(format!("seg{i}")), capacity, PART, GEMMA)?;
    lines.push_str(&format!("seg{i}\t{len}\t{total}\n"));
  }
  copy_range(
    &mut embedding,
    embedding_bytes,
    &dest.join(format!("{stem}.embed.bin")),
  )?;
  fs::write(dest.join("session.tsv"), lines)?;
  Ok(())
}

#[test]
fn vendor_staging_keeps_loader_names_and_sizes() -> Result<()> {
  use Vendor::*;
  for (family, capacity, counts) in [
    (FireflyE4b, 16384, &[6u64][..]),
    (Firefly12b, 40960, &[7, 7][..]),
    (Rknnai9b, 57344, &[5, 5][..]),
  ] {
    let layout = family.layout();
    assert_eq!(layout.capacity, capacity);
    let parts: Vec<_> = layout
      .stages
      .iter()
      .map(|(_, _, n)| n.div_ceil(PART))
      .collect();
    assert_eq!(parts, counts);
  }
  let root = tempfile::tempdir()?;
  let src = root.path().join("source");
  fs::create_dir(&src)?;
  let out = root.path().join("package");
  fs::create_dir(&out)?;
  let local = VendorLayout {
    embeddings: &[("Qwen3.5-9B-llm", 4)],
    stages: &[
      ("Qwen3.5-9B-llm_seg0", "Qwen3.5-9B-llm_seg0", 9),
      ("Qwen3.5-9B-llm_seg1", "Qwen3.5-9B-llm_seg1", 8),
    ],
    ..Rknnai9b.layout()
  };
  for (i, &(model, stem, n)) in local.stages.iter().enumerate() {
    fs::write(src.join(format!("{model}.rknn")), b"RKNXtest")?;
    fs::write(
      src.join(format!("{stem}.weight")),
      vec![i as u8; n as usize],
    )?;
  }
  fs::write(src.join("Qwen3.5-9B-llm.embed.bin"), b"data")?;
  assert!(Rknnai9b.pack(&src, &out).is_err());
  assert!(fs::read_dir(&out)?.next().is_none());
  Rknnai9b.stage(&src, &out, local)?;
  assert_eq!(fs::read(out.join("Qwen3.5-9B-llm_seg0-0"))?, vec![0; 9]);
  assert_eq!(fs::read(out.join("Qwen3.5-9B-llm_seg1-0"))?, vec![1; 8]);
  assert_eq!(fs::read(out.join("Qwen3.5-9B-llm_seg1.rknn"))?, b"RKNXtest");
  assert_eq!(fs::read(out.join("Qwen3.5-9B-llm.embed.bin"))?, b"data");
  assert_eq!(super::manifest::write(&out)?, 6);
  assert_eq!(super::manifest::verify(&out)?, 6);
  fs::write(out.join("Qwen3.5-9B-llm_seg1-0"), b"short")?;
  assert!(super::manifest::verify(&out).is_err());
  Ok(())
}

#[test]
fn vendor_paths_and_headers_are_checked_before_copying() -> Result<()> {
  let root = tempfile::tempdir()?;
  let src = root.path().join("original");
  let dest = root.path().join("new");
  fs::create_dir(&src)?;
  fs::create_dir(&dest)?;
  let model = src.join("llm_gemma-4-e4b-it-16384.rknn");
  let actual = src.join("model");
  fs::write(&actual, b"RKNXtest")?;
  std::os::unix::fs::symlink(&actual, &model)?;
  assert!(regular(&model).is_err());
  fs::remove_file(&model)?;
  fs::write(&model, b"notRKNN")?;
  let e = Vendor::FireflyE4b.pack(&src, &dest).unwrap_err();
  assert!(e.to_string().contains("Invalid Session model"));
  assert!(Vendor::FireflyE4b.pack(&src, &src).is_err());
  assert!(fs::read_dir(&dest)?.next().is_none());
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
  let save = |header: &serde_json::Value| {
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
  let src = root.join("vendor");
  let out = root.join("firefly");
  fs::create_dir(&src)?;
  fs::create_dir(&out)?;
  let reduced = VendorLayout {
    capacity: 3,
    embeddings: &[("gemma-4-12b-it", 4)],
    stages: &[
      ("gemma-4-12b-it-40960_seg0", "gemma-4-12b-it_seg0", 3),
      ("gemma-4-12b-it_seg1", "gemma-4-12b-it_seg1", 3),
    ],
    ..Vendor::Firefly12b.layout()
  };
  fs::write(src.join("gemma-4-12b-it.embed.bin"), b"data")?;
  for &(model, stem, _) in reduced.stages {
    fs::write(src.join(format!("{model}.rknn")), b"RKNXtest")?;
    fs::write(src.join(format!("{stem}.weight")), b"123")?;
    fs::copy(&source, src.join(format!("{stem}.safetensors")))?;
  }
  Vendor::Firefly12b.stage(&src, &out, reduced)?;
  assert!(out.join("gemma-4-12b-it-40960_seg0.rknn").is_file());
  for i in 0..2 {
    let part = out.join(format!("seg{i}"));
    assert_eq!(fs::read(part.join("weights-0"))?, b"123");
    let name = "rope_cos_cache_1.f16";
    assert_eq!(fs::read(part.join(name))?, fs::read(dest.join(name))?);
  }
  header["rope_cos_cache_0"]["shape"] = json!([1, 3, 256]);
  save(&header)?;
  assert!(rotary(&mut regular(&source)?, &dest, 3, GEMMA)
    .unwrap_err()
    .to_string()
    .contains("rope_cos_cache_0"));
  fs::remove_dir_all(root)?;
  Ok(())
}
