use super::*;
use specferry_inference::artifacts::Sdk;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use tempfile::tempdir;

#[path = "../../../support/np101/fixture.rs"]
mod fixture;

const ID: &str = "a00102030405060708090a0b0c0d0e0f";

fn pack(root: &Path, records: &str, data: &[u8]) -> Result<()> {
  fs::write(root.join("weights.bin"), data)?;
  fs::write(
    root.join("weights.index"),
    format!("specferry-np101-weights 2 {ID}\n{records}"),
  )?;
  Ok(())
}

#[test]
fn foreign_sdk_is_rejected_before_driver_reads() -> Result<()> {
  let other = if runtime_profile().target == "ep" {
    "np101-soc-riscv64"
  } else {
    "F53A3E6EFBB7D0FD7D4617C"
  };
  for profile in [other, "unsupported"] {
    let sdk = Sdk {
      profile: profile.into(),
      libraries: Default::default(),
    };
    let error = runtime_profile::validate_sdk_profile(&sdk).unwrap_err();
    assert!(error.to_string().contains("SDK profile differs"));
  }
  let dir = tempdir()?;
  write_runtime_profile(dir.path())?;
  let data = specferry_inference::artifacts::read_json(&dir.path().join("platform.json"))?;
  assert_eq!(data["target"], runtime_profile().target);
  assert_eq!(data["architecture"], runtime_profile().architecture);
  Ok(())
}

#[test]
fn driver_identity_requires_matching_size_build_and_loaded_note() -> Result<()> {
  let mut header = [0; 100];
  header[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
  header[16..20].copy_from_slice(&[1, 0, 243, 0]);
  header[64..80].copy_from_slice(&[4, 0, 0, 0, 20, 0, 0, 0, 3, 0, 0, 0, b'G', b'N', b'U', 0]);
  header[80..].copy_from_slice(&[
    0xdc, 0x07, 0xde, 0x5f, 0xb7, 0x4b, 0x1c, 0x60, 0xd0, 0xc5, 0xe3, 0xd4, 0xa5, 0x9a, 0x9c, 0x1f,
    0x6d, 0x6c, 0x96, 0xcb,
  ]);
  identity::check_soc_driver(20_890_032, &header, Some(&header[64..]))?;
  assert!(identity::check_soc_driver(20_890_064, &header, None).is_err());
  assert!(identity::check_soc_driver(24_972_960, &header, None).is_err());
  assert!(identity::check_soc_driver(20_890_032, &header, Some(&[])).is_err());
  Ok(())
}

#[test]
fn binary_fixtures_preserve_nontext_bytes_and_fail_truncation() -> Result<()> {
  let dir = tempdir()?;
  let data: Vec<_> = [0u16, 0x8000, 1, 0xffff]
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .collect();
  fs::write(dir.path().join("bits.bin"), &data)?;
  assert_eq!(
    fixture::read_bytes(dir.path(), "bits.bin", data.len())?,
    data
  );
  assert!(fixture::read_bytes(dir.path(), "bits.bin", data.len() + 1).is_err());
  assert!(fs::write(dir.path(), data).is_err());
  Ok(())
}

#[test]
fn dimensions_and_byte_counts_are_bounded() -> Result<()> {
  assert_eq!(
    TensorSpec::new(DataType::Float32, [128, 128, 16]).bytes()?,
    1 << 20
  );
  assert_eq!(parse_shape("256,2,512")?, [256, 2, 512]);
  for invalid in [
    "",
    "0,4",
    "-1,2",
    "3,",
    "2,,3",
    "4294967296",
    " 2",
    "1,1,1,1,1,1,1,1,1",
  ] {
    assert!(parse_shape(invalid).is_err(), "{invalid}");
  }
  let n = u32::MAX as usize;
  assert!(TensorSpec::new(DataType::Float32, [n, n, 8])
    .elements()
    .is_err());
  let large = TensorSpec::new(DataType::Float32, [n, n]);
  assert_eq!(large.elements()?, n * n);
  assert!(large.bytes().is_err());
  assert!(parse_dtype("BF16").is_err());
  Ok(())
}

#[test]
fn weight_store_requires_exact_records_and_ownership() -> Result<()> {
  let temp = tempdir()?;
  let root = temp.path();
  let mut bytes = vec![0; 72];
  bytes[64..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
  pack(root, "norm F32 1 0 4\nproj F16 2,2 64 8\n", &bytes)?;
  let store = WeightStore::new(root)?;
  assert_eq!(store.pack_id(), ID);
  let record = store.find("proj")?;
  assert!(store.find("lm_head.weight").is_err());
  assert_eq!(store.read(record, 4, 4)?, [5, 6, 7, 8]);
  assert!(store.read(record, 7, 2).is_err());
  assert!(store.read(record, usize::MAX, 1).is_err());
  assert!(store.read(&record.clone(), 0, 1).is_err());
  for text in [
    "norm F32 1 0 4\nnorm F16 2,2 64 8",
    "norm F32 1 0 4\nproj F16 2,2 63 8",
    "norm F32 1 0 4\nproj F16 2,3 64 8",
    "norm F32 1 0 4",
    "norm I32 1 0 4\nproj F16 2,2 64 8",
    "norm F32 1 0 4\nproj F16 2,2 64 8 extra",
    "norm F32 1 +0 4\nproj F16 2,2 64 8",
  ] {
    pack(root, text, &bytes)?;
    assert!(WeightStore::new(root).is_err(), "{text}");
  }
  pack(root, "proj F16 2,2 0 8", &bytes[..7])?;
  assert!(WeightStore::new(root).is_err());
  assert!(store.read(record, 0, 8).is_err());
  fs::write(
    root.join("weights.index"),
    "specferry-np101-weights 2 invalid\nproj F16 1 0 2",
  )?;
  assert!(WeightStore::new(root).is_err());
  let other = tempdir()?;
  fs::write(
    other.path().join("weights.index"),
    format!("specferry-np101-weights 2 {ID}\n"),
  )?;
  symlink(root.join("weights.bin"), other.path().join("weights.bin"))?;
  assert!(WeightStore::new(other.path()).is_err());
  Ok(())
}

#[test]
fn weights_preserve_half_values_and_offsets_are_in_source_bytes() -> Result<()> {
  let temp = tempdir()?;
  let half = [0u16, 0x8000, 0x3c00, 0xbc00, 1, 0x3ff, 0x400, 0x7bff];
  let bytes = half
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .collect::<Vec<_>>();
  pack(temp.path(), "affine F16 8 0 16", &bytes)?;
  let store = WeightStore::new(temp.path())?;
  let record = store.find("affine")?;
  let prepare = |dtype, count, offset| {
    prepare_weight_chunk(&store, record, TensorSpec::new(dtype, [count, 1]), offset)
  };
  let unit = 2.0f32.powi(-24);
  let expected = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    unit,
    1023.0 * unit,
    1024.0 * unit,
    65504.0,
  ];
  let expanded = expected
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect::<Vec<_>>();
  assert_eq!(prepare(DataType::Float32, 8, 0)?, expanded);
  assert_eq!(prepare(DataType::Float16, 8, 0)?, bytes);
  assert_eq!(prepare(DataType::Float32, 2, 4)?, expanded[8..16]);
  assert!(prepare(DataType::Int32, 8, 0).is_err());
  assert!(prepare(DataType::Float32, 1, 1).is_err());
  assert!(prepare(DataType::Float32, 9, 0).is_err());
  Ok(())
}

#[test]
fn cache_writer_only_accepts_validated_two_dimensional_geometry() -> Result<()> {
  use DataType::*;
  let index = TensorSpec::new(Int32, [1]);
  let storage = TensorSpec::new(Float16, [8, 8]);
  let column = TensorSpec::new(Float16, [8, 1]);
  validate_cache_append(column, index, storage)?;
  assert!(validate_cache_append(
    TensorSpec::new(Float16, [8, 1, 2]),
    index,
    TensorSpec::new(Float16, [8, 8, 2])
  )
  .is_err());
  for bad in [
    TensorSpec::new(Float16, [8, 4]),
    TensorSpec::new(Float32, [8, 1]),
  ] {
    assert!(validate_cache_append(bad, index, storage).is_err());
  }
  assert!(validate_cache_append(column, TensorSpec::new(Int32, [2]), storage).is_err());
  let kv = KvSpec {
    heads: 3,
    head_dim: 16,
    capacity: 8,
  };
  kv.validate()?;
  assert_eq!((kv.tensor().bytes()?, kv.token_bytes()?), (768, 192));
  KvSpec {
    heads: 16,
    head_dim: 64,
    capacity: 2048,
  }
  .validate()?;
  assert!(KvSpec {
    capacity: 2049,
    ..kv
  }
  .validate()
  .is_err());
  assert!(DeltaSpec {
    hidden: 64,
    heads: u32::MAX as usize,
    key_dim: 8,
    value_dim: 8,
    convolution_width: 3,
    epsilon: 1e-6,
  }
  .validate()
  .is_err());
  Ok(())
}

#[test]
fn mapped_transfer_rejects_overlap_overflow_and_bad_regions() -> Result<()> {
  use tensor::{patch_layout, validate_stride};
  let spec = TensorSpec::new(DataType::Float16, [8, 16, 2]);
  let (shape, bytes) = patch_layout(spec, &[1, 4, 0], &[7, 6, 2])?;
  assert_eq!((shape, bytes), ([6, 2, 2], 48));
  assert!(patch_layout(spec, &[0, 0], &[8, 1]).is_err());
  assert!(patch_layout(spec, &[0, 0, 0], &[8, 17, 1]).is_err());
  assert!(patch_layout(spec, &[0, 1, 0], &[8, 1, 1]).is_err());
  validate_stride(3, 2, shape, [2, 16, 32])?;
  for stride in [[1, 16, 32], [2, 10, 32], [2, 16, 24], [2, 16, usize::MAX]] {
    assert!(validate_stride(3, 2, shape, stride).is_err());
  }
  Ok(())
}

#[test]
fn independent_budgets_include_temporary_wrappers_and_alias_lifetimes() -> Result<()> {
  let budget = MemoryBudget::new(64)?;
  let weights = budget.reserve(true, 64)?;
  let owner = budget.reserve(false, 40)?;
  let alias = owner.clone();
  drop(owner);
  assert_eq!(budget.live(false), 40);
  assert!(budget.reserve(false, 25).is_err());
  assert!(budget.reserve(true, 1).is_err());
  assert!(budget.reserve(false, usize::MAX).is_err());
  let temporary = budget.reserve(false, 24)?;
  assert_eq!(budget.peak(false), 64);
  drop(temporary);
  let wrapper = alias.clone();
  drop(alias);
  assert_eq!(budget.live(false), 40);
  drop((wrapper, weights));
  assert_eq!((budget.live(false), budget.live(true)), (0, 0));
  assert_eq!((budget.peak(false), budget.peak(true)), (64, 64));
  Ok(())
}

#[test]
fn model_and_probe_limits_remain_distinct() -> Result<()> {
  let gib = SEGMENT_PAYLOAD_LIMIT;
  for limit in [1408 << 20, 1472 << 20] {
    let budget = MemoryBudget::with_extended_constants(limit)?;
    let weights = budget.reserve(true, limit)?;
    let state = budget.reserve(false, gib)?;
    assert!(budget.reserve(true, 1).is_err());
    assert!(budget.reserve(false, 1).is_err());
    drop((weights, state));
    assert_eq!((budget.live(true), budget.live(false)), (0, 0));
    assert!(MemoryBudget::with_extended_constants(limit + 1).is_err());
  }
  assert!(MemoryBudget::new(4 * gib).is_err());
  assert!(MemoryBudget::for_capacity_probe(4 * gib + 1).is_err());
  let probe = MemoryBudget::for_capacity_probe(4 * gib)?;
  let allocation = probe.reserve(true, 4 * gib)?;
  assert!(probe.reserve(true, 1).is_err());
  drop(allocation);
  assert_eq!(probe.live(true), 0);
  Ok(())
}
