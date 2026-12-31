use super::*;
use crate::{
  validate::{Comparator, Kernel, BLOCK},
  Cli,
};
use clap::Parser;
use serde_json::json;
use specferry_inference::fp16;
use std::{fs, os::unix::fs::DirBuilderExt, path::PathBuf};

struct Fixture {
  root: PathBuf,
  reference: PathBuf,
  actual: PathBuf,
  request: Value,
  metadata: Value,
}

impl Fixture {
  fn new(label: &str) -> Self {
    let root = std::env::temp_dir().join(format!("sf-np101-qwen-{label}-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
    let reference = root.join("request");
    let actual = root.join("native");
    fs::create_dir(&reference).unwrap();
    fs::create_dir(&actual).unwrap();
    let data = Self {
      root,
      reference,
      actual,
      request: json!({"capacity":7, "repeats":2, "tokens":[5]}),
      metadata: json!({"consumed":3, "stop_reason":"eos", "snapshots":{
        "hidden":{"shape":[1,1,4], "dtype":"<f2"},
        "recurrent":{"shape":[1,2,2,2], "dtype":"<f4"},
        "keys":{"shape":[1,2,3,3], "dtype":"<f2"},
        "values":{"shape":[1,2,3,3], "dtype":"<f2"},
      }}),
    };
    data.write();
    for name in ["hidden", "recurrent", "keys", "values"] {
      let bytes = match name {
        "hidden" => 0x3c00u16.to_le_bytes().repeat(4),
        "recurrent" => 1f32.to_le_bytes().repeat(8),
        _ => (0..42)
          .flat_map(|i| {
            let x = if name == "keys" {
              i as f32
            } else {
              -(i as f32)
            };
            fp16::from_float(x).to_le_bytes()
          })
          .collect(),
      };
      let expected = if matches!(name, "keys" | "values") {
        [&bytes[..18], &bytes[42..60]].concat()
      } else {
        bytes.clone()
      };
      fs::write(
        data.reference.join(format!("expected.{name}.bin")),
        expected,
      )
      .unwrap();
      for i in 0..2 {
        fs::write(data.actual.join(format!("measured.{i}.{name}.bin")), &bytes).unwrap();
      }
    }
    data
  }

  fn write(&self) {
    fs::write(
      self.reference.join("request.json"),
      self.request.to_string(),
    )
    .unwrap();
    fs::write(
      self.reference.join("reference.json"),
      self.metadata.to_string(),
    )
    .unwrap();
  }

  fn compare(&self) -> Result<crate::common::Report> {
    Comparator::new(2, Kernel::Auto)?.np101_qwen(&self.reference, &self.actual)
  }
}

impl Drop for Fixture {
  fn drop(&mut self) {
    fs::remove_dir_all(&self.root).unwrap();
  }
}

#[test]
fn read_only_per_head_visibility_and_state_tolerance() {
  let data = Fixture::new("visible");
  let keys = data.actual.join("measured.1.keys.bin");
  let original = fs::read(&keys).unwrap();
  let pairs = pairs(&data.reference, &data.actual).unwrap();
  let result = Cli::try_parse_from([
    "specferry",
    "analyze",
    "output",
    "--np101-qwen",
    "--reference",
    data.reference.to_str().unwrap(),
    "--actual",
    data.actual.to_str().unwrap(),
    "--threads",
    "1",
    "--kernel",
    "scalar",
    "--json",
  ])
  .unwrap()
  .query()
  .unwrap();
  assert!(result.errors.is_empty());
  assert_eq!(result.rows.len(), 8);
  assert_eq!(result.rows, data.compare().unwrap().rows);
  // This fixture writes sorted JSON keys, unlike prepare_reference's insertion order.
  let contracts = [
    ("hidden", Dtype::F16, 4, 0.08, 0.02),
    ("keys", Dtype::F16, 18, 0.08, 0.02),
    ("recurrent", Dtype::F32, 8, 0.008, 0.001),
    ("values", Dtype::F16, 18, 0.08, 0.02),
  ];
  for (i, row) in result.rows.iter().enumerate() {
    let (name, dtype, elements, atol, rtol) = contracts[i / 2];
    assert_eq!(row["id"], format!("request.{}.{name}", i % 2));
    assert_eq!(pairs[i].dtype, Some(dtype));
    assert_eq!(row["elements"], elements);
    assert_eq!(row["atol"], atol);
    assert_eq!(row["rtol"], rtol);
    assert_eq!(row["identical"], true);
  }
  assert_eq!(fs::read(keys).unwrap(), original);
  assert_eq!(fs::read_dir(&data.actual).unwrap().count(), 8);
  assert_eq!(fs::read_dir(&data.reference).unwrap().count(), 6);
  let specs = &data.metadata["snapshots"];
  let original = format!(
    r#"{{"consumed":3,"snapshots":{{"hidden":{},"recurrent":{},"keys":{},"values":{}}}}}"#,
    specs["hidden"], specs["recurrent"], specs["keys"], specs["values"],
  );
  fs::write(data.reference.join("reference.json"), original).unwrap();
  let rows = data.compare().unwrap().rows;
  assert_eq!(rows[2]["id"], "request.0.recurrent");
  assert_eq!(rows[4]["id"], "request.0.keys");
}

#[test]
fn missing_or_wrong_sizes_reject_the_entire_batch() {
  let data = Fixture::new("files");
  for path in [
    data.reference.join("expected.hidden.bin"),
    data.actual.join("measured.1.values.bin"),
  ] {
    let original = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    for damaged in [
      None,
      Some(original[..original.len() - 1].to_vec()),
      Some([&original[..], &[0]].concat()),
    ] {
      if let Some(bytes) = damaged {
        fs::write(&path, bytes).unwrap();
      }
      let error = data.compare().err().unwrap().to_string();
      assert!(error.contains("wrong-size") && error.contains(path.to_str().unwrap()));
    }
    fs::write(path, original).unwrap();
  }
}

#[test]
fn reject_bad_metadata_before_comparison() {
  let mut data = Fixture::new("metadata");
  for (path, bad) in [
    ("/snapshots/recurrent/dtype", json!("<i4")),
    ("/snapshots/hidden/shape", json!([1, true, 4])),
    ("/snapshots/hidden/shape", json!([])),
    ("/snapshots/hidden/shape", json!([0])),
    ("/snapshots/hidden/shape", json!([u64::MAX, 2])),
    ("/snapshots/hidden/shape", json!([u64::MAX])),
    ("/snapshots/keys/shape", json!([1, 2, 1, 9])),
    ("/consumed", json!(0)),
    ("/consumed", json!(2)),
    ("/consumed", json!(true)),
    ("/capacity", json!(2)),
    ("/capacity", json!(u64::MAX)),
    ("/repeats", json!(0)),
    ("/repeats", json!(4)),
    ("/repeats", json!(1.5)),
  ] {
    let original = (data.request.clone(), data.metadata.clone());
    let value = data
      .request
      .pointer_mut(path)
      .or_else(|| data.metadata.pointer_mut(path));
    *value.unwrap() = bad;
    data.write();
    assert!(data.compare().is_err(), "{path}");
    (data.request, data.metadata) = original;
  }
  for shape in [json!([1, 2, 1, 9]), json!([1, 2, 9])] {
    for key in ["keys", "values"] {
      data.metadata["snapshots"][key]["shape"] = shape.clone();
    }
    data.write();
    assert!(data.compare().is_err());
  }
}

#[test]
fn matching_contracts_and_exact_snapshot_set_are_required() {
  let mut data = Fixture::new("specs");
  let specs = data.metadata["snapshots"].as_object_mut().unwrap();
  let hidden = specs.remove("hidden").unwrap();
  data.write();
  assert!(data.compare().is_err());
  data.metadata["snapshots"]["hidden"] = hidden;
  data.metadata["snapshots"]["other"] = json!({});
  data.write();
  assert!(data.compare().is_err());
  data.metadata["snapshots"]
    .as_object_mut()
    .unwrap()
    .remove("other");
  data.metadata["snapshots"]["keys"]["layout"] = json!("shifted");
  data.write();
  assert!(data.compare().is_err());
}

#[test]
fn all_capacity_visible_and_threshold_failures_are_enforced() {
  let mut data = Fixture::new("full");
  data.request = json!({"capacity":3, "repeats":1});
  data.write();
  for name in ["keys", "values"] {
    fs::copy(
      data.reference.join(format!("expected.{name}.bin")),
      data.actual.join(format!("measured.0.{name}.bin")),
    )
    .unwrap();
  }
  assert!(data.compare().unwrap().errors.is_empty());
  let hidden = fp16::from_float(1.02).to_le_bytes().repeat(4);
  fs::write(data.actual.join("measured.0.hidden.bin"), hidden).unwrap();
  let state = 1.02f32.to_le_bytes().repeat(8);
  fs::write(data.actual.join("measured.0.recurrent.bin"), state).unwrap();
  let result = data.compare().unwrap();
  assert_eq!(result.rows.len(), 4);
  assert_eq!(result.rows[0]["passed"], true);
  assert_eq!(result.rows[0]["identical"], false);
  assert_eq!(result.summary["failed"], 1);
  assert_eq!(result.errors.len(), 1);
  assert!(result.errors[0].contains("request.0.recurrent"));
}

#[test]
fn padded_heads_cross_blocks_and_report_packed_indices() {
  let mut data = Fixture::new("blocks");
  let consumed = BLOCK / 16 + 1;
  let visible = consumed * 4;
  data.request = json!({"capacity":consumed+1, "repeats":3});
  data.metadata["consumed"] = json!(consumed);
  for name in ["hidden", "recurrent"] {
    fs::copy(
      data.actual.join(format!("measured.0.{name}.bin")),
      data.actual.join(format!("measured.2.{name}.bin")),
    )
    .unwrap();
  }
  let mut head = 1f32.to_le_bytes().repeat(visible);
  head.extend(f32::NAN.to_le_bytes().repeat(4));
  let mut full = head.repeat(4);
  for name in ["keys", "values"] {
    let spec = json!({"shape":[2,2,consumed,4],"dtype":"<f4"});
    data.metadata["snapshots"][name] = spec;
    let reference = data.reference.join(format!("expected.{name}.bin"));
    fs::write(reference, 1f32.to_le_bytes().repeat(visible * 4)).unwrap();
    for index in 0..3 {
      fs::write(
        data.actual.join(format!("measured.{index}.{name}.bin")),
        &full,
      )
      .unwrap();
    }
  }
  data.write();
  assert!(data.compare().unwrap().errors.is_empty());
  let offset = 2 * head.len() + 4;
  full[offset..offset + 4].copy_from_slice(&2f32.to_le_bytes());
  let path = data.actual.join("measured.2.values.bin");
  fs::write(&path, &full).unwrap();
  let result = data.compare().unwrap();
  assert_eq!(result.summary["comparisons"], 12);
  assert_eq!(result.summary["failed"], 1);
  assert_eq!(result.rows[11]["first_failed_index"], 2 * visible + 1);
  assert_eq!(result.rows[11]["failed_elements"], 1);
  full[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
  fs::write(path, &full).unwrap();
  let error = &data.compare().unwrap().errors[0];
  assert!(error.contains(&format!(
    "Nonfinite difference at element {}",
    2 * visible + 1
  )));
}

#[test]
fn reject_incompatible_options_and_untrusted_layouts() {
  let base = ["specferry", "analyze", "output", "--np101-qwen"];
  assert!(Cli::try_parse_from(base).is_err());
  let paths = ["--reference", "request", "--actual", "native"];
  for opt in [
    "--snapshots",
    "--batch=pairs",
    "--dtype=f16",
    "--elements=10",
    "--row-elements=2",
    "--atol=1",
    "--rtol=1",
    "--bitwise",
  ] {
    assert!(
      Cli::try_parse_from(base.into_iter().chain(paths).chain([opt])).is_err(),
      "{opt}"
    );
  }
  let pair = json!({"id":"x","reference":"a","actual":"b","dtype":"f16",
    "prefixes":{"visible":1,"stride":20}});
  assert!(Pair::parse(&pair.to_string(), Path::new(".")).is_err());
}
