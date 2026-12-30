use super::super::tests::{graph, sparse, stage, write, Scratch};
use super::*;
use std::os::unix::fs::symlink;

fn banks(tmp: &Scratch) -> (PathBuf, PathBuf, Budget, Budget) {
  let make = |tag: &str, narrow: bool| {
    let dir = tmp.0.join(tag);
    let mut items: Budget = (0..42)
      .map(|i| (format!("layer-{i:02}/attention"), MIB))
      .collect();
    items.insert("ple".into(), MIB);
    if narrow {
      for head in 0..4 {
        items.insert(format!("head{head}"), MIB);
      }
      write(
        &dir.join("placement.tsv"),
        "specferry-gemma4-e4b-c512-w4a16-v1\n",
      );
    }
    for name in items.keys() {
      write(&dir.join(name).join("model.weight"), "w");
    }
    let mode = if narrow { "1 packed" } else { "128 producers" };
    write(
      &dir.join("bank.txt"),
      format!("gemma4-e4b-c512-w4a16-v1 {mode}\n"),
    );
    write(&dir.join("costs.json"), json!(items).to_string());
    (dir, items)
  };
  let (m1, a) = make("m1", true);
  let (m128, b) = make("m128", false);
  (m1, m128, a, b)
}

#[test]
fn combined_banks_count_all_loads_and_enforce_core_card_and_weight_limits() {
  let temp = Scratch::new("combined");
  let (single, wide, mut a, mut b) = banks(&temp);
  let check = || paired_plan(&single, &wide, None, None);
  let pair = check().unwrap();
  let placements = pair.placements.into_iter().collect::<Bindings>();
  assert_eq!(placements.len(), 90);
  assert_eq!(pair.weight_bytes, 90);
  assert_eq!(placements["layer-10/attention"], (0, 2));
  assert_eq!(placements["wide/layer-11/attention"], (1, 7));
  assert_eq!(placements["wide/layer-41/attention"], (3, 5));
  assert_eq!(placements["head3"], (3, 2));
  assert_eq!(
    pair.bytes_by_core[0],
    [3, 3, 4, 3, 3, 3, 4, 2].map(|n| n * MIB)
  );
  a.insert("ple".into(), 510 * MIB);
  write(&single.join("costs.json"), json!(a).to_string());
  assert!(check().err().unwrap().to_string().contains("Card 0"));
  for (dir, items) in [(&single, &mut a), (&wide, &mut b)] {
    for (k, n) in items.iter_mut() {
      *n = if k == "ple" { MIB } else { 145 * MIB };
    }
    write(&dir.join("costs.json"), json!(items).to_string());
  }
  assert!(check().err().unwrap().to_string().contains("Card 0"));
  let weight = single.join("layer-00/attention/model.weight");
  fs::remove_file(&weight).unwrap();
  sparse(&weight, 1025 * MIB);
  assert!(check().err().unwrap().to_string().contains("weight size"));
}

#[test]
fn integrated_m1_rejects_other_precision_and_limits_w8_overrides_to_c1024() {
  let temp = Scratch::new("integrated");
  let (single, wide, a, mut b) = banks(&temp);
  fs::remove_file(single.join("bank.txt")).unwrap();
  write(
    &single.join("plan.json"),
    json!({"bytes_by_graph":[a]}).to_string(),
  );
  let check = || paired_plan(&single, &wide, None, None);
  for (cap, bits, target) in [(512, 6, 0), (1024, 4, 0), (1024, 6, 0), (1024, 8, 4)] {
    let h = format!("gemma4-e4b-c{cap}-w{bits}a16-v1");
    write(
      &single.join("placement.tsv"),
      format!("specferry-{h} packed-m1\n"),
    );
    assert!(check().is_err());
    write(&wide.join("bank.txt"), format!("{h} 128 producers\n"));
    let placements: Bindings = check().unwrap().placements.into_iter().collect();
    assert_eq!(placements.len(), 90);
    for i in 0..42 {
      let name = format!("layer-{i:02}/attention");
      let core = match (cap, i) {
        (1024, 21 | 32) => target,
        (1024, 33) => 3,
        _ => i % 4 + 4,
      };
      assert_eq!(placements[&name], (i * 4 / 42, i % 4));
      assert_eq!(placements[&format!("wide/{name}")], (i * 4 / 42, core));
    }
  }
  for (n, valid) in [(525, true), (550, false)] {
    b.insert("layer-21/attention".into(), n * MIB);
    write(&wide.join("costs.json"), json!(b).to_string());
    assert_eq!(check().is_ok(), valid);
  }
  let profile = "gemma4-e4b-c2048-w6a16-v1";
  b.insert("layer-21/attention".into(), MIB);
  write(&wide.join("costs.json"), json!(b).to_string());
  write(
    &single.join("placement.tsv"),
    format!("specferry-{profile} packed-m1\n"),
  );
  write(&wide.join("bank.txt"), format!("{profile} 128 producers\n"));
  write(&wide.join("attention.tsv"), REPEAT_KV);
  assert!(check().is_err());
  write(&single.join("attention.tsv"), REPEAT_KV);
  assert!(check().is_ok());
}

#[test]
fn archived_reader_overlay_must_alias_the_budgeted_directories() {
  let temp = Scratch::new("readers");
  let (single, wide, mut costs, _) = banks(&temp);
  let base = temp.0.join("base");
  let readers = temp.0.join("readers");
  fs::create_dir(&base).unwrap();
  let mut base_costs = Budget::new();
  for key in ["ple", "head0", "head1", "head2", "head3"] {
    fs::rename(single.join(key), base.join(key)).unwrap();
    base_costs.insert(key.into(), costs.remove(key).unwrap());
  }
  fs::rename(single.join("placement.tsv"), base.join("placement.tsv")).unwrap();
  write(&single.join("costs.json"), json!(costs).to_string());
  write(
    &wide.join("bank.txt"),
    "gemma4-e4b-c512-w4a16-v1 128 packed\n",
  );
  write(
    &readers.join("bank.txt"),
    "gemma4-e4b-c512-w4a16-v1 128 separate\n",
  );
  for i in 24..42 {
    let key = format!("layer-{i}");
    symlink(wide.join(&key), readers.join(key)).unwrap();
  }
  let check = |overlay| paired_plan(&single, &wide, Some((&base, &base_costs)), overlay);
  assert_eq!(check(Some(&readers)).unwrap().weight_bytes, 90);
  assert!(check(None).is_err());
  fs::remove_file(readers.join("layer-24")).unwrap();
  symlink(wide.join("layer-25"), readers.join("layer-24")).unwrap();
  assert!(check(Some(&readers)).is_err());
}

#[test]
fn projection_reuse_checks_precision_and_staged_digest() {
  let temp = Scratch::new("reuse");
  let (_, wide, _, _) = banks(&temp);
  write(&wide.join("ple/model.rknn"), "graph");
  manifest::write(&wide).unwrap();
  let dest = temp.0.join("bank");
  let mut target = stage(&dest);
  assert!(reuse_projection(&wide, &mut target, "w8a16").is_err());
  assert_eq!(reuse_projection(&wide, &mut target, "w4a16").unwrap(), MIB);
  assert_eq!(
    dest.join("ple/model.weight").metadata().unwrap().ino(),
    wide.join("ple/model.weight").metadata().unwrap().ino()
  );
  write(&wide.join("ple/model.rknn"), "changed");
  assert!(manifest::write_checked(&dest, &target.inherited).is_err());
}

#[test]
fn full_e4b_export_stages_only_compatible_ports_and_reuses_fixed_banks() {
  let temp = Scratch::new("e4b");
  let (single, _, _, _) = banks(&temp);
  manifest::write(&single).unwrap();
  let src = temp.0.join("src");
  let args = PackE4bBank {
    paths: Paths {
      converted: src.clone(),
      output: temp.0.join("package"),
    },
    rows: 128,
    capacity: 512,
    precision: "w4a16".into(),
    packed: false,
    packed_producers: true,
    base: None,
    rotary: None,
    paired_m1: Some(single),
    ple_bank: None,
  };
  for i in 0..42usize {
    let dir = src.join(format!("layer-{i:02}"));
    let local = i % 6 != 5;
    let width = if local { 256 } else { 512 };
    let owner = i.min(if local { 22 } else { 23 });
    let slots = if owner == i { 384 } else { 512 };
    graph(&dir.join("attention"), e4b_ports(i < 24, i >= 24), MIB);
    let meta = json!({"model":"gemma4_text","precision":"w4a16","cores":1,"rows":128,
        "fixture":false,"layer":i,"packed":i<24,"capacity":512,
        "cache_owner":owner,"cache_shape":[1,2,slots,width]});
    write(&dir.join("layer.json"), meta.to_string());
  }
  graph(&src.join("ple"), PLE, MIB);
  let meta = json!({"model":"gemma4_text","precision":"w4a16","cores":1,
    "rows":128,"fixture":false,"part":"ple"});
  write(&src.join("ple/part.json"), meta.to_string());
  let layer = src.join("layer-24/layer.json");
  let mut invalid = metadata(&layer).unwrap();
  invalid["attention_layout"] = json!(REPEAT_KV);
  write(&layer, invalid.to_string());
  assert!(args.run().is_err());
  invalid["attention_layout"] = Value::Null;
  write(&layer, invalid.to_string());
  assert_eq!(args.run().unwrap().summary["payload_files"], 89);
  assert_eq!(manifest::verify(&args.paths.output).unwrap(), 89);
}
