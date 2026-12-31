use super::*;
use std::os::unix::fs::{symlink, DirBuilderExt, MetadataExt};

pub(super) struct Scratch(pub PathBuf);

impl Scratch {
  pub fn new(label: &str) -> Self {
    let dir =
      std::env::temp_dir().join(format!("specferry-package-{label}-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    Scratch(dir)
  }
}

impl Drop for Scratch {
  fn drop(&mut self) {
    fs::remove_dir_all(&self.0).unwrap();
  }
}

pub(super) fn write(path: &Path, data: impl AsRef<[u8]>) {
  fs::create_dir_all(path.parent().unwrap()).unwrap();
  fs::write(path, data).unwrap();
}

pub(super) fn sparse(path: &Path, bytes: u64) {
  fs::create_dir_all(path.parent().unwrap()).unwrap();
  File::create_new(path).unwrap().set_len(bytes).unwrap();
}

pub(super) fn stage(root: &Path) -> Stage<'_> {
  fs::create_dir(root).unwrap();
  Stage {
    root,
    inherited: Inventory::new(),
    overlay: Inventory::new(),
    peaks: None,
  }
}

pub(super) fn graph(path: &Path, ports: Ports, total: u64) {
  write(&path.join("model.weight"), b"w");
  write(&path.join("model.rknn"), b"graph");
  let port = |name: &&str| json!({"name":name,"type":"float16","plan_core_id":0,"plan_size":64});
  let report = json!({
    "header":{"io_configs":[{"inputs":ports.0.iter().map(port).collect::<Vec<_>>(),
      "outputs":ports.1.iter().map(port).collect::<Vec<_>>()}]},
    "sub_models":[{"compute_graphs":[{"memory_allocations":[
      {"core_index":0,"weights_size":1,"total_size":total}]}]}]});
  write(
    &path.join("tmp/model_report.html"),
    format!("const modelData = {report};\n"),
  );
}

#[test]
fn graph_payload_guards_apply_before_publication_and_never_replace_files() {
  let temp = Scratch::new("safety");
  let src = temp.0.join("source");
  let output = temp.0.join("package");
  let args = Paths {
    converted: src.clone(),
    output: output.clone(),
  };
  let pack = || args.package(&[], |s| s.graph(&src, "attention", 1 << 30).map(|_| ()));
  sparse(&src.join("model.weight"), (1 << 30) + 1);
  write(&src.join("model.rknn"), b"graph");
  assert!(pack().err().unwrap().to_string().contains("1 GiB"));
  write(&src.join("model.weight"), b"w");
  fs::remove_file(src.join("model.rknn")).unwrap();
  assert!(pack().is_err());
  symlink(src.join("model.weight"), src.join("model.rknn")).unwrap();
  assert!(pack().is_err());
  fs::remove_file(src.join("model.rknn")).unwrap();
  write(&src.join("model.rknn"), b"");
  assert!(pack().is_err());
  assert!(!output.exists());
  assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
  write(&src.join("model.rknn"), b"graph");
  assert_eq!(pack().unwrap().summary["payload_files"], 2);
  assert_eq!(manifest::verify(&output).unwrap(), 2);
  assert!(pack().is_err());
  for file in GRAPH_FILES {
    assert_eq!(
      src.join(file).metadata().unwrap().ino(),
      output
        .join("attention")
        .join(file)
        .metadata()
        .unwrap()
        .ino()
    );
  }
  let child = Paths {
    converted: output.clone(),
    output: output.join("other"),
  };
  assert!(child.package(&[], |_| Ok(())).is_err());
}

#[test]
fn grouped_ties_follow_export_order_and_reject_invalid_previous_bindings() {
  let costs = std::array::from_fn(|card| {
    vec![
      (format!("z{card}"), MIB),
      (format!("a{card}"), MIB),
      (format!("large{card}"), MIB + 1),
    ]
  });
  let (pins, usage) = grouped(&costs, None, 512, 4083).unwrap();
  assert_eq!(pins["z0"], (0, 1));
  assert_eq!(pins["a0"], (0, 2));
  assert_eq!(usage[0], [MIB + 1, MIB, MIB, 0, 0, 0, 0, 0]);
  assert_eq!(grouped(&costs, Some(&pins), 512, 4083).unwrap().1, usage);
  for pair in [(1, 1), (0, 8)] {
    let mut bad = pins.clone();
    bad.insert("z0".into(), pair);
    assert!(grouped(&costs, Some(&bad), 512, 4083).is_err());
  }
  let mut extra = pins.clone();
  extra.insert("unexpected".into(), (0, 0));
  assert!(grouped(&costs, Some(&extra), 512, 4083).is_err());
  let mut missing = pins;
  missing.remove("z0");
  assert!(grouped(&costs, Some(&missing), 512, 4083).is_err());
}

#[test]
fn extended_budgets_remain_opt_in_and_fixed_kv_only_relaxes_two_cores() {
  let mut costs = std::array::from_fn(|c| {
    (0..8)
      .map(|i| {
        (
          format!("{c}-{i}"),
          if i == 0 { 546 * MIB } else { 495 * MIB },
        )
      })
      .collect()
  });
  assert!(grouped(&costs, None, 512, 4083).is_err());
  assert_eq!(grouped(&costs, None, 550, 4800).unwrap().1[0][0], 546 * MIB);
  costs[0].push(("head".into(), 194 * MIB));
  assert!(grouped(&costs, None, 550, 4800).is_err());

  let mut costs =
    std::array::from_fn(|c| vec![(format!("{c}-0"), 590 * MIB), (format!("{c}-1"), 590 * MIB)]);
  assert!(Costs(costs.clone()).place(None, (592, 5000), true).is_ok());
  costs[0].push(("additional".into(), 550 * MIB));
  assert!(Costs(costs).place(None, (592, 5000), true).is_err());
}

#[test]
fn manifest_rejects_repeated_keys_and_tampered_inheritance() {
  let temp = Scratch::new("inherit");
  let dir = &temp.0;
  write(&dir.join("one"), b"first");
  manifest::write(dir).unwrap();
  let sums = manifest::verified(dir, &["one"]).unwrap();
  let text = read(&dir.join("payload.tsv")).unwrap();
  write(
    &dir.join("payload.tsv"),
    format!("{text}{}\tone\n", sums["one"]),
  );
  assert!(manifest::verified(dir, &["one"]).is_err());
  fs::remove_file(dir.join("payload.tsv")).unwrap();
  write(&dir.join("one"), b"truncated");
  assert!(manifest::write_checked(dir, &sums).is_err());
}
