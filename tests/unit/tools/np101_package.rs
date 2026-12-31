//! Small, synthetic SoC publications. No executable or vendor library is loaded.
use super::*;
use crate::np101::{board, wire};
use std::os::unix::fs::{symlink, PermissionsExt};

#[path = "np101_fixture.rs"]
mod np101_fixture;
use np101_fixture::{fixture, MODEL, PACK};

fn publish(root: &Path) -> Result<()> {
  let p = Package::local(root)?;
  save(&root.join(RECEIPT), &p.receipt)
}

#[test]
fn only_the_selected_qwen_publication_and_its_executables_are_admitted() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let root = tmp.path().join("bundle");
  let doc = fixture(&root, MODEL, 1)?;
  let package = Package::local(&root)?;
  assert_eq!(
    package.command(tmp.path())?[0],
    root.join("bin/specferry_qwen_generate")
  );
  for family in ["opt", "unknown", ""] {
    let mut bad = doc.clone();
    bad["model_family"] = json!(family);
    assert!(Manifest::parse(&bad).is_err(), "{family}");
  }
  let mut missing = doc.clone();
  missing.as_object_mut().unwrap().remove("model_family");
  assert!(Manifest::parse(&missing).is_err());
  for (path, executable) in [
    ("bin/specferry_opt_graph_generate", true),
    ("bin/unexpected", false),
    ("runtime/program", true),
    ("request/model.json", false),
  ] {
    let mut bad = doc.clone();
    bad["files"][path] = json!({"bytes":20,"executable":executable});
    bad["payload_bytes"] = json!(package.manifest.payload_bytes + 20);
    assert!(Manifest::parse(&bad).is_err(), "{path}");
  }
  for path in [
    "request/request.json",
    "request/expected.keys.bin",
    "model/model-id.txt",
  ] {
    let mut bad = doc.clone();
    bad["files"].as_object_mut().unwrap().remove(path);
    bad["payload_bytes"] =
      json!(package.manifest.payload_bytes - package.manifest.files[path].bytes);
    assert!(Manifest::parse(&bad).is_err(), "{path}");
  }
  for path in [WEIGHT_MANIFEST, "request/request.json"] {
    let file = root.join(path);
    let original = read(&file)?;
    for key in ["repo_id", "revision", "pack_id"] {
      let mut bad = original.clone();
      bad[key] = json!("x".repeat(original[key].as_str().unwrap().len()));
      save(&file, &bad)?;
      assert_eq!(file.metadata()?.len(), package.manifest.files[path].bytes);
      assert!(Package::local(&root).is_err(), "{path} {key}");
    }
    save(&file, &original)?;
  }
  Package::local(&root)?;
  Ok(())
}

#[test]
fn rechecking_a_deployment_rejects_same_size_changes_to_execution_inputs() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let root = tmp.path().join("bundle");
  fixture(&root, MODEL, 1)?;
  let check = || Package::open(&root, true, true);
  check()?;
  for (name, changed) in [
    ("tokens.txt", "1 7 8"),
    ("policy.txt", "248320 128 1 248044 16 1"),
    ("policy.txt", "248320 128 0 248045 16 1"),
    ("policy.txt", "248320 128 0 248044 15 1"),
    ("policy.txt", "248320 128 0 248044 16 2"),
  ] {
    let path = root.join("request").join(name);
    let original = fs::read(&path)?;
    assert_eq!(original.len(), changed.len());
    fs::write(&path, changed)?;
    assert!(check().is_err(), "{changed}");
    // A failed deployment must not prevent the host from collecting its evidence.
    Package::local(&root)?;
    fs::write(&path, original)?;
  }
  Ok(())
}

#[test]
fn missing_executables_wrong_abi_unsafe_paths_and_undeclared_files_are_rejected() -> Result<()> {
  let tmp = tempfile::tempdir()?;
  let root = tmp.path().join("a");
  let doc = fixture(&root, MODEL, 1)?;
  let p = Package::local(&root)?;
  assert_eq!(p.request.options.constant_limit(), 1 << 30);
  for invalid in [
    "../escapes",
    "/absolute",
    "weights/./bad",
    "weights//bad",
    "model/verify-cache/c",
  ] {
    let mut bad = doc.clone();
    bad["files"][invalid] = json!({"bytes":0,"executable":false});
    assert!(Manifest::parse(&bad).is_err());
  }
  for id in [PROGRAM, SUPERVISOR] {
    let mut bad = doc.clone();
    bad["files"][id]["executable"] = json!(false);
    assert!(Manifest::parse(&bad).is_err());
    fs::set_permissions(root.join(id), fs::Permissions::from_mode(0o600))?;
    assert!(Package::local(&root).is_err());
    fs::set_permissions(root.join(id), fs::Permissions::from_mode(0o700))?;
  }
  for key in [
    "bundle_id",
    "model_id",
    "pack_id",
    "driver_parameters",
    "sdk",
  ] {
    let mut bad = doc.clone();
    bad[key] = Value::Null;
    assert!(Manifest::parse(&bad).is_err());
  }
  fs::write(root.join("unlisted"), "unknown")?;
  assert!(Package::local(&root).is_err());
  fs::remove_file(root.join("unlisted"))?;
  symlink(root.join(INDEX), root.join("unexpected"))?;
  assert!(Package::local(&root).is_err());
  fs::remove_file(root.join("unexpected"))?;
  fs::write(root.join(PROGRAM), [0; 20])?;
  assert!(Package::local(&root).is_err());
  Ok(())
}

#[test]
fn unchanged_lengths_cannot_reuse_a_receipt_after_a_file_replacement() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let root = dir.path().join("a");
  fixture(&root, MODEL, 1)?;
  publish(&root)?;
  Package::open(&root, true, true)?.require_receipt()?;
  let replaced = root.join("model/layer.nb");
  save(&root.join("temp"), &json!({}))?;
  assert_eq!(root.join("temp").metadata()?.len(), 3);
  fs::rename(root.join("temp"), replaced)?;
  let current = Package::open(&root, true, true)?;
  assert!(current.require_receipt().is_err());
  fs::write(root.join("model/model-id.txt"), format!("{PACK}\n"))?;
  assert!(Package::open(&root, true, true).is_err());
  Ok(())
}

#[test]
fn reuse_prefers_full_match_and_binds_source_receipt_without_shadowing() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let parent = dir.path();
  let a = parent.join("a");
  let b = parent.join("b");
  let other = "33333333333333333333333333333333";
  fixture(&a, other, 1)?;
  fixture(&b, MODEL, 2)?;
  publish(&a)?;
  publish(&b)?;
  let target = parent.join("new");
  let doc = fixture(&target, MODEL, 3)?;
  assert!(reuse(&target, &doc, &["../invalid".into()]).is_err());
  let shared = reuse(&target, &doc, &["a".into(), "b".into()])?;
  assert!(shared.contains(&WEIGHTS.to_owned()));
  assert!(shared.contains(&"model/layer.nb".to_string()));
  assert_eq!(read(&target.join(SOURCE))?["sibling"], "b");
  assert!(Package::open(&target, true, true).is_err());
  for dir in MODEL_DIRS {
    fs::remove_dir_all(target.join(dir))?;
  }
  let p = Package::open(&target, true, true)?;
  let args = p.command(parent)?;
  assert_eq!(args[1], b.join("weights"));
  assert_eq!(args[2], b.join("model"));
  assert_eq!(args[3], target.join("request"));
  let weights_only = parent.join("different");
  let doc = fixture(&weights_only, other, 4)?;
  let shared = reuse(&weights_only, &doc, &["b".into()])?;
  assert_eq!(shared.len(), 3);
  fs::remove_dir_all(weights_only.join("weights"))?;
  let q = Package::open(&weights_only, true, true)?;
  assert_eq!(q.command(parent)?[2], weights_only.join("model"));
  assert!(board::upload_files(&q.manifest, &[PROGRAM.to_owned()]).is_err());
  let mut wrong = q.doc.clone();
  wrong["files"][INDEX]["bytes"] = json!(1);
  wrong["payload_bytes"] = json!(q.manifest.payload_bytes - q.manifest.files[INDEX].bytes + 1);
  assert!(Manifest::parse(&wrong)?.share(&p.manifest).is_empty());
  save(&b.join(RECEIPT), &read(&b.join(RECEIPT))?)?;
  assert!(Package::open(&target, true, true).is_err());
  Ok(())
}

#[test]
fn wire_rejects_unknown_frames_truncation_trailing_bytes_and_linked_parents() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let root = dir.path();
  let mut bytes = Vec::new();
  wire::send(&mut bytes, &json!({"topic":"test"}))?;
  assert_eq!(wire::receive(&mut bytes.as_slice())?["topic"], "test");
  assert!(wire::receive(&mut &[0xff; 4][..]).is_err());
  for (i, (name, data)) in [
    ("../bad", &b"12"[..]),
    ("a", b"1"),
    ("b", b"123"),
    ("link/x", b"12"),
  ]
  .into_iter()
  .enumerate()
  {
    if i == 3 {
      symlink(dir.path(), root.join("link"))?;
    }
    let files = wire::Files::from([(name.into(), 2)]);
    assert!(wire::read_files(root, &files, &mut &data[..], |_| false).is_err());
  }
  let files = wire::Files::from([("data/x".into(), 2)]);
  wire::read_files(root, &files, &mut &b"12"[..], |_| false)?;
  let mut out = Vec::new();
  wire::write_files(root, &files, &mut out)?;
  assert_eq!(out, b"12");
  Ok(())
}

#[test]
fn transfer_stops_before_writing_the_block_after_a_fault() -> Result<()> {
  let dir = tempfile::tempdir()?;
  let root = dir.path();
  let files = wire::Files::from([("large".into(), (1 << 20) + 4), ("next".into(), 1)]);
  let mut checks = 0;
  let result = wire::read_checked_files(
    root,
    &files,
    &mut std::io::repeat(1),
    |_| false,
    || {
      checks += 1;
      if checks == 3 {
        return Err("kernel fault".into());
      }
      Ok(())
    },
  );
  assert_eq!(result.unwrap_err().to_string(), "kernel fault");
  assert_eq!(fs::metadata(root.join("large"))?.len(), 1 << 20);
  assert!(!root.join("next").try_exists()?);
  Ok(())
}
