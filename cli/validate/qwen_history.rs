//! QwenRows writes 56 layer tensors, a token stream and two TSV indices.
//! Treat the indices as part of the comparison, never as floating point data.
use super::{compare_tensors, Comparator, Report, Result};
use serde_json::{json, Value};
use specferry_inference::text::qwen_delta_layer;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const CAPACITY: usize = 2048;
const LAYERS: usize = 32;

pub(super) fn recognizes(names: &BTreeSet<String>) -> bool {
  // QwenRows::replay also exports the 56 tensors alone, without generation history.
  names.contains("blocks.tsv")
    || (names.contains("l0-conv.f32")
      && (names.contains("tokens.u32") || names.contains("state.tsv")))
}

struct Index {
  state: String,
  blocks: String,
  tokens: Vec<u8>,
  committed: usize,
  pending: usize,
  stop: String,
}

fn table(dir: &Path, name: &str, max_bytes: u64) -> Result<String> {
  let path = dir.join(name);
  if fs::metadata(&path)?.len() > max_bytes {
    return Err(format!("Oversized Qwen3.5 index {name}").into());
  }
  Ok(fs::read_to_string(path)?)
}

impl Index {
  fn read(dir: &Path) -> Result<Self> {
    let state = table(dir, "state.tsv", 128)?;
    let mut lines = state.lines();
    if lines.next() != Some("committed_rows\tpending_rows\tstop_reason") {
      return Err("Unexpected Qwen3.5 state.tsv header".into());
    }
    let fields: Vec<_> = lines.next().unwrap_or_default().split('\t').collect();
    let [committed, pending, stop] = fields.as_slice() else {
      return Err("Malformed Qwen3.5 state.tsv".into());
    };
    let committed = committed.parse::<usize>()?;
    let pending = pending.parse::<usize>()?;
    let stop = stop.to_string();
    if lines.next().is_some()
      || !(1..=CAPACITY).contains(&committed)
      || !matches!(
        (pending, stop.as_str()),
        (0, "prefix") | (1, "eos" | "max_new_tokens")
      )
      || committed + pending > CAPACITY
    {
      return Err("Invalid committed positions or stop reason in state.tsv".into());
    }
    let blocks = table(dir, "blocks.tsv", (CAPACITY * 16) as u64)?;
    let mut lines = blocks.lines();
    if lines.next() != Some("position\twidth\tvalid") {
      return Err("Unexpected Qwen3.5 blocks.tsv header".into());
    }
    let mut next = 0;
    for line in lines {
      let fields: Vec<_> = line.split('\t').collect();
      let [position, width, valid] = fields.as_slice() else {
        return Err("Malformed Qwen3.5 blocks.tsv".into());
      };
      let width = width.parse::<usize>()?;
      let valid = valid.parse::<usize>()?;
      if position.parse::<usize>()? != next
        || !matches!(width, 1 | 128)
        || next % width != 0
        || next + width > CAPACITY
        || !(1..=width).contains(&valid)
      {
        return Err(format!("Invalid Qwen3.5 block at position {next}").into());
      }
      next += valid;
    }
    let path = dir.join("tokens.u32");
    if next != committed || fs::metadata(&path)?.len() != ((committed + pending) * 4) as u64 {
      return Err("Qwen3.5 state, blocks and token positions disagree".into());
    }
    let tokens = fs::read(path)?;
    let mut eos = false;
    for word in tokens.chunks_exact(4) {
      let id = u32::from_le_bytes(word.try_into()?);
      if id >= 248320 {
        return Err("Out-of-range Qwen3.5 token".into());
      }
      eos = matches!(id, 248044 | 248046);
    }
    if pending == 1 && eos != (stop == "eos") {
      return Err("Qwen3.5 pending prediction disagrees with stop reason".into());
    }
    Ok(Self {
      state,
      blocks,
      tokens,
      committed,
      pending,
      stop,
    })
  }
}

fn metadata(name: &str, a: &[u8], b: &[u8], stride: usize) -> Value {
  let first = a
    .iter()
    .zip(b)
    .position(|(x, y)| x != y)
    .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())));
  json!({
    "file":name, "kind":"metadata", "identical":first.is_none(), "passed":first.is_none(),
    "first_failed_index":first.map(|i| i / stride), "bitwise":true,
    "reference_bytes":a.len(), "actual_bytes":b.len()
  })
}

/// Shapes follow the snapshot writer, including the two live KV banks in
/// [key/value, position, channel, head] order without device padding.
fn tensors(rows: usize) -> Vec<(String, usize, &'static str, Vec<usize>)> {
  let mut tensors = Vec::new();
  for i in 0..LAYERS {
    if !qwen_delta_layer(i) {
      tensors.push((format!("l{i}-kv.f16"), i, "kv", vec![2, rows, 256, 4]));
    } else {
      tensors.push((format!("l{i}-conv.f32"), i, "conv", vec![8192, 4]));
      tensors.push((format!("l{i}-recur.f32"), i, "recur", vec![32, 128, 128]));
    }
  }
  tensors
}

pub(super) fn compare(
  comparator: &mut Comparator,
  expected: &Path,
  actual: &Path,
  names: BTreeSet<String>,
  atol: f64,
  rtol: f64,
  bitwise: bool,
) -> Result<Report> {
  let mut required: BTreeSet<_> = tensors(1).into_iter().map(|t| t.0).collect();
  required.extend(["tokens.u32", "blocks.tsv", "state.tsv"].map(String::from));
  if let Some(name) = required.symmetric_difference(&names).next() {
    return Err(format!("Invalid Qwen3.5 snapshot file set near {name}, expected 59 files").into());
  }
  let read = |dir: &Path| Index::read(dir).map_err(|e| format!("{}: {e}", dir.display()));
  let a = read(expected)?;
  let b = read(actual)?;
  let mut common = BTreeSet::new();
  let mut rows = vec![
    metadata("state.tsv", a.state.as_bytes(), b.state.as_bytes(), 1),
    metadata("blocks.tsv", a.blocks.as_bytes(), b.blocks.as_bytes(), 1),
    metadata("tokens.u32", &a.tokens, &b.tokens, 4),
  ];
  let mut different_sizes = Vec::new();
  let specs = tensors(a.committed);
  for ((name, layer, kind, shape), (_, _, _, other)) in specs.iter().zip(tensors(b.committed)) {
    let width = if *kind == "kv" { 2 } else { 4 };
    for (dir, dims) in [(expected, shape), (actual, &other)] {
      let bytes = (width * dims.iter().product::<usize>()) as u64;
      if fs::metadata(dir.join(name))?.len() != bytes {
        return Err(format!("{}: expected {bytes} bytes for {name}", dir.display()).into());
      }
    }
    if *shape == other {
      common.insert(name.clone());
    } else {
      different_sizes.push(name.clone());
      rows.push(
        json!({"file":name,"kind":kind,"layer":layer,"shape":shape,"actual_shape":other,
        "identical":false,"passed":false,"reason":"shape_mismatch"}),
      );
    }
  }
  let mut report = compare_tensors(comparator, expected, actual, common, atol, rtol, bitwise)?;
  report.extend_columns(&[
    "layer",
    "kind",
    "shape",
    "actual_shape",
    "first_failed_index",
  ]);
  for mut row in report.rows.drain(..) {
    let (_, layer, kind, shape) = specs
      .iter()
      .find(|t| row["file"] == t.0)
      .ok_or("Unknown Qwen3.5 tensor")?;
    row["layer"] = json!(layer);
    row["kind"] = json!(kind);
    row["shape"] = json!(shape);
    rows.push(row);
  }
  rows[3..].sort_by_key(|r| r["layer"].as_u64());
  let different: Vec<_> = rows.iter().filter(|r| r["identical"] == false).collect();
  let layers: BTreeSet<_> = different
    .iter()
    .filter_map(|r| r["layer"].as_u64())
    .collect();
  let failed = rows.iter().filter(|r| r["passed"] == false).count();
  let summary = &mut report.summary;
  summary["layout"] = json!("qwen3.5-9b-c2048-history");
  summary["files"] = json!(rows.len());
  summary["identical_files"] = json!(rows.len() - different.len());
  summary["identical"] = json!(different.is_empty());
  summary["different_files"] = json!(different.iter().map(|r| &r["file"]).collect::<Vec<_>>());
  summary["different_layers"] = json!(layers);
  // The ordinary --snapshots first_* fields use lexical filename order.
  summary["first_difference"] = json!(different.iter().filter_map(|r| r["file"].as_str()).min());
  summary["tensors"] = json!(specs.len());
  summary["failed_tensors"] = json!(rows[3..].iter().filter(|r| r["passed"] == false).count());
  summary["first_failed_tensor"] = json!(rows[3..]
    .iter()
    .filter(|r| r["passed"] == false)
    .filter_map(|r| r["file"].as_str())
    .min());
  summary["shape_mismatches"] = json!(different_sizes);
  summary["committed_rows"] = json!(a.committed);
  summary["actual_committed_rows"] = json!(b.committed);
  summary["pending_rows"] = json!(a.pending);
  summary["actual_pending_rows"] = json!(b.pending);
  summary["stop_reason"] = json!(a.stop);
  summary["actual_stop_reason"] = json!(b.stop);
  summary["passed"] = json!(failed == 0);
  if failed != 0 {
    report
      .errors
      .push(format!("{failed} Qwen3.5 history files failed comparison"));
  }
  report.rows = rows;
  Ok(report)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::validate::Kernel;
  use std::io::{Seek, SeekFrom, Write};

  fn sample(dir: &Path) -> Result<()> {
    fs::create_dir(dir)?;
    fs::write(
      dir.join("state.tsv"),
      "committed_rows\tpending_rows\tstop_reason\n3\t1\tmax_new_tokens\n",
    )?;
    fs::write(
      dir.join("blocks.tsv"),
      "position\twidth\tvalid\n0\t128\t3\n",
    )?;
    fs::write(dir.join("tokens.u32"), [0; 16])?;
    for (file, _, kind, _) in tensors(3) {
      let bytes = match kind {
        "conv" => 8192 * 4 * 4,
        "recur" => 32 * 128 * 128 * 4,
        "kv" => 2 * 3 * 256 * 4 * 2,
        _ => unreachable!(),
      };
      fs::File::create_new(dir.join(file))?.set_len(bytes)?;
    }
    Ok(())
  }

  #[test]
  fn compare_full_history_and_reject_incomplete_pairs() -> Result<()> {
    let root = std::env::temp_dir().join(format!("sf-history-check-{}", std::process::id()));
    fs::create_dir(&root)?;
    let a = root.join("a");
    let b = root.join("b");
    sample(&a)?;
    sample(&b)?;
    let mut comparator = Comparator::new(4, Kernel::Auto)?;
    let compare = |pool: &mut Comparator| pool.snapshots(&a, &b, 0., 0., true);
    let r = compare(&mut comparator)?;
    assert_eq!(r.summary["identical_files"], 59);
    assert_eq!(r.summary["tensors"], 56);
    assert!(r.errors.is_empty());
    assert_eq!(r.rows[9]["shape"], json!([2, 3, 256, 4]));
    for name in ["l10-recur.f32", "l2-conv.f32"] {
      let mut file = fs::OpenOptions::new().write(true).open(b.join(name))?;
      file.seek(SeekFrom::Start(65536))?;
      file.write_all(&(-0f32).to_le_bytes())?;
    }
    let r = compare(&mut comparator)?;
    assert_eq!(r.summary["identical_files"], 57);
    assert_eq!(r.summary["different_layers"], json!([2, 10]));
    assert_eq!(r.summary["first_difference"], "l10-recur.f32");
    assert_eq!(r.summary["failed_elements"], 2);
    assert_eq!(r.rows[7]["first_failed_index"], 16384);
    assert!(!r.errors.is_empty());
    fs::write(
      b.join("blocks.tsv"),
      "position\twidth\tvalid\n0\t1\t1\n1\t1\t1\n2\t1\t1\n",
    )?;
    fs::write(
      b.join("tokens.u32"),
      [1u32, 0, 0, 0].map(u32::to_le_bytes).concat(),
    )?;
    let r = comparator.snapshots(&a, &b, 10., 10., false)?;
    assert_eq!(r.summary["failed_tensors"], 0);
    assert_eq!(r.summary["passed"], false);
    assert_eq!(r.summary["identical_files"], 55);
    assert_eq!(r.rows[2]["first_failed_index"], 0);
    fs::write(b.join("blocks.tsv"), "position\twidth\tvalid\n1\t128\t3\n")?;
    assert!(compare(&mut comparator).is_err());
    fs::write(b.join("blocks.tsv"), "position\twidth\tvalid\n0\t128\t2\n")?;
    fs::write(
      b.join("state.tsv"),
      "committed_rows\tpending_rows\tstop_reason\n2\t1\teos\n",
    )?;
    fs::write(b.join("tokens.u32"), [0; 12])?;
    assert!(Index::read(&b).is_err());
    fs::write(
      b.join("tokens.u32"),
      [0u32, 0, 248044].map(u32::to_le_bytes).concat(),
    )?;
    assert!(compare(&mut comparator).is_err()); // Live KV shape still contains three positions.
    for layer in (3..LAYERS).step_by(4) {
      let name = format!("l{layer}-kv.f16");
      fs::OpenOptions::new()
        .write(true)
        .open(b.join(name))?
        .set_len(2 * 2 * 256 * 4 * 2)?;
    }
    let r = compare(&mut comparator)?;
    assert_eq!(r.summary["shape_mismatches"].as_array().unwrap().len(), 8);
    assert_eq!(r.summary["failed_tensors"], 10);
    assert_eq!(r.summary["actual_stop_reason"], "eos");
    for dir in [&a, &b] {
      fs::remove_file(dir.join("l13-recur.f32"))?;
    }
    assert!(compare(&mut comparator).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
  }
}
