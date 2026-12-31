//! Stage single-core RKNN3 exports for the SpecFerry graph loader.
mod e4b;
mod m1;
mod qwen4;
mod unified;
pub(super) use e4b::PackE4bBank;
pub(super) use m1::PackGraphs;
pub(super) use qwen4::{copy_table, shard_header, PackQwen4, PatchQwen4, Qwen4Inputs};
pub(super) use unified::PackUnifiedBank;

use super::{manifest, publish, report};
use crate::common::Report;
use crate::platform::rk1828::compiler::{graph_cost, Layout};
use crate::workflow::placement::{grouped, Bindings, Usage, MIB};
use clap::Args;
use manifest::Inventory;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use specferry_inference::text::{GEMMA4_FULL_WIDTH, GEMMA4_SLIDING_WIDTH, QWEN35_ROTARY_WIDTH};
use specferry_inference::Result;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(super) const GRAPH_FILES: [&str; 2] = ["model.rknn", "model.weight"];
const REPEAT_KV: &str = "repeat-current-kv-v1";
const DEFAULT_LIMITS: (u64, u64) = (512, 4083);
const EXTENDED_LIMITS: (u64, u64) = (550, 4800);

#[derive(Args)]
struct Paths {
  /// Root of local compiled graphs and their export metadata.
  #[arg(long)]
  converted: PathBuf,
  /// New directory on the same filesystem as the compiled files.
  #[arg(long)]
  output: PathBuf,
}

fn read(path: &Path) -> Result<String> {
  fs::read_to_string(path).map_err(|e| format!("Could not read {}: {e}", path.display()).into())
}

fn metadata(path: &Path) -> Result<Value> {
  serde_json::from_str(&read(path)?)
    .map_err(|e| format!("Invalid metadata {}: {e}", path.display()).into())
}

fn require(info: &Value, expected: Value, label: &str) -> Result<()> {
  for (key, value) in expected.as_object().expect("expected fields") {
    if info.get(key) != Some(value) {
      return Err(format!("Incompatible {label} field {key}, expected {value}").into());
    }
  }
  Ok(())
}

fn file_size(path: &Path) -> Result<u64> {
  let meta = path
    .symlink_metadata()
    .map_err(|e| format!("Cannot inspect {}: {e}", path.display()))?;
  if !meta.is_file() || meta.len() == 0 {
    return Err(format!("Expected a nonempty regular file: {}", path.display()).into());
  }
  Ok(meta.len())
}

fn weight_size(dir: &Path) -> Result<u64> {
  let n = file_size(&dir.join("model.weight"))?;
  if n > (1 << 30) {
    return Err(format!("Graph weight size exceeds 1 GiB in {}", dir.display()).into());
  }
  Ok(n)
}

struct Stage<'a> {
  root: &'a Path,
  inherited: Inventory,
  overlay: Inventory,
  peaks: Option<[u64; 4]>,
}

impl Paths {
  fn package(
    &self,
    inputs: &[Option<&Path>],
    build: impl FnOnce(&mut Stage) -> Result<()>,
  ) -> Result<Report> {
    let parent = self
      .output
      .parent()
      .filter(|p| !p.as_os_str().is_empty())
      .unwrap_or(Path::new("."))
      .canonicalize()?;
    for root in std::iter::once(self.converted.as_path()).chain(inputs.iter().flatten().copied()) {
      if parent.starts_with(root.canonicalize()?) {
        return Err(format!("Destination must be outside {}", root.display()).into());
      }
    }
    let mut peaks = None;
    let count = publish(&self.output, |root| {
      let mut stage = Stage {
        root,
        inherited: Inventory::new(),
        overlay: Inventory::new(),
        peaks: None,
      };
      build(&mut stage)?;
      peaks = stage.peaks;
      manifest::write_overlay(root, &stage.inherited, stage.overlay)
    })?;
    let mut result = report(&self.output, count);
    if let Some(values) = peaks {
      result.summary["peak_core_bytes_by_card"] = json!(values);
    }
    Ok(result)
  }
}

impl Stage<'_> {
  fn text(&self, name: &str, bytes: impl AsRef<[u8]>) -> Result<()> {
    File::create_new(self.root.join(name))?.write_all(bytes.as_ref())?;
    Ok(())
  }

  fn json(&self, name: &str, data: impl Serialize) -> Result<()> {
    let mut out = File::create_new(self.root.join(name))?;
    serde_json::to_writer_pretty(&mut out, &data)?;
    out.write_all(b"\n")?;
    Ok(())
  }

  fn plan(&mut self, usage: Usage, data: impl Serialize) -> Result<()> {
    self.peaks = Some(usage.map(|row| row.into_iter().max().unwrap()));
    self.json("plan.json", data)
  }

  fn link(&self, source: &Path, name: &str, bytes: u64) -> Result<()> {
    if file_size(source)? != bytes {
      return Err(format!("Invalid tensor size in {}", source.display()).into());
    }
    let dest = self.root.join(name);
    fs::create_dir_all(dest.parent().unwrap())?;
    fs::hard_link(source, &dest).map_err(|e| format!("Cannot link {}: {e}", source.display()))?;
    if file_size(&dest)? != bytes {
      return Err(format!("Payload changed while staging {name}").into());
    }
    Ok(())
  }

  fn inherit(&mut self, inventory: &Inventory, name: &str) -> Result<()> {
    let bytes = inventory
      .get(name)
      .ok_or_else(|| format!("Missing base entry for {name}"))?;
    self.inherited.insert(name.into(), *bytes);
    Ok(())
  }

  fn graph(&self, source: &Path, name: &str, cost: u64) -> Result<u64> {
    let weight = weight_size(source)?;
    if weight > cost {
      return Err(format!("Weight exceeds planned memory for {name}").into());
    }
    for file in GRAPH_FILES {
      let src = source.join(file);
      let bytes = if file == "model.weight" {
        weight
      } else {
        file_size(&src)?
      };
      self.link(&src, &format!("{name}/{file}"), bytes)?;
    }
    Ok(weight)
  }

  fn compiled(&self, source: &Path, name: &str, ports: Ports, layout: Layout) -> Result<u64> {
    let html = read(&source.join("tmp/model_report.html"))?;
    let bytes = graph_cost(&html, weight_size(source)?, ports.0, ports.1, layout)
      .map_err(|e| format!("{}: {e}", source.display()))?;
    self.graph(source, name, bytes)?;
    Ok(bytes)
  }
}

type Ports = (&'static [&'static str], &'static [&'static str]);
const HEAD: Ports = (&["hidden"], &["logits"]);
const PLE: Ports = (&["hidden", "table"], &["ple"]);
const PACKED: Ports = (&["bundle", "history"], &["result"]);
const ATTENTION: Ports = (
  &["hidden", "cos", "sin", "key", "value", "mask"],
  &["result", "new_key", "new_value"],
);
fn e4b_ports(packed: bool, reader: bool) -> Ports {
  if packed {
    return PACKED;
  }
  (
    &["hidden", "cos", "sin", "key", "value", "mask", "ple"],
    if reader { &["result"] } else { ATTENTION.1 },
  )
}

// Serialize maps in export order. Sorting by name changes both equal-cost placement
// and the corresponding plan.json entry.
#[derive(Default)]
struct Costs([Vec<(String, u64)>; 4]);

struct Ordered<'a, V>(&'a [(String, V)]);
impl<V: Serialize> Serialize for Ordered<'_, V> {
  fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_map(self.0.iter().map(|(name, n)| (name, n)))
  }
}

impl Serialize for Costs {
  fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(self.0.iter().map(|v| Ordered(v)))
  }
}

#[derive(Serialize)]
struct Plan {
  bytes_by_graph: Costs,
  bytes_by_core: Usage,
  #[serde(skip_serializing_if = "std::ops::Not::not")]
  fixed_kv_budget: bool,
}

impl Costs {
  fn add(&mut self, card: usize, name: &str, cost: u64) {
    self.0[card].push((name.into(), cost));
  }

  fn place(
    self,
    fixed: Option<&Bindings>,
    limits: (u64, u64),
    fixed_kv: bool,
  ) -> Result<(Bindings, Plan)> {
    let (placement, usage) = grouped(&self.0, fixed, limits.0, limits.1)?;
    if fixed_kv {
      for (i, row) in usage.iter().enumerate() {
        if row[2..].iter().any(|&n| n >= 550 * MIB) {
          return Err(format!("Card {i} exceeds the ordinary core budget").into());
        }
      }
    }
    Ok((
      placement,
      Plan {
        bytes_by_graph: self,
        bytes_by_core: usage,
        fixed_kv_budget: fixed_kv,
      },
    ))
  }
}

#[derive(Deserialize)]
struct Prior {
  bytes_by_graph: [BTreeMap<String, u64>; 4],
  bytes_by_core: Usage,
  #[serde(default)]
  fixed_kv_budget: bool,
}

struct Base<'a> {
  root: &'a Path,
  placements: Bindings,
  costs: [BTreeMap<String, u64>; 4],
  sums: Inventory,
}

impl<'a> Base<'a> {
  fn open(root: &'a Path, check: impl FnOnce(&str, bool) -> Result<(u64, u64)>) -> Result<Self> {
    let sums = manifest::verified(root, &["placement.tsv", "plan.json"])?;
    let text = read(&root.join("placement.tsv"))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("Empty base placement")?;
    let prior: Prior = serde_json::from_str(&read(&root.join("plan.json"))?)?;
    let limits = check(header, prior.fixed_kv_budget)?;
    let mut placements = Bindings::new();
    for line in lines {
      let mut fields = line.split('\t');
      let (Some(name), Some(card), Some(core)) = (fields.next(), fields.next(), fields.next())
      else {
        return Err("Invalid base placement".into());
      };
      if placements
        .insert(name.into(), (card.parse()?, core.parse()?))
        .is_some()
      {
        return Err(format!("Duplicate graph in base package: {name}").into());
      }
      if header.ends_with(" pair4") {
        let bytes = fields.next().ok_or("Missing pair cost")?.parse::<u64>()?;
        let weight = fields.next().ok_or("Missing pair weight")?.parse::<u64>()?;
        if prior
          .bytes_by_graph
          .get(card.parse::<usize>()?)
          .and_then(|g| g.get(name))
          != Some(&bytes)
          || weight == 0
          || weight > bytes.min(1 << 30)
        {
          return Err(format!("Invalid pair budget for {name}").into());
        }
      }
      if fields.next().is_some() {
        return Err("Expected a three-column base placement".into());
      }
    }
    let costs = Costs(
      prior
        .bytes_by_graph
        .each_ref()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect()),
    );
    let (_, plan) = costs.place(Some(&placements), limits, prior.fixed_kv_budget)?;
    if plan.bytes_by_core != prior.bytes_by_core {
      return Err("Inconsistent base budget".into());
    }
    Ok(Self {
      root,
      placements,
      costs: prior.bytes_by_graph,
      sums,
    })
  }

  fn graph(&self, stage: &mut Stage, card: usize, name: &str) -> Result<u64> {
    let &cost = self.costs[card]
      .get(name)
      .ok_or_else(|| format!("No base cost for {name}"))?;
    for file in GRAPH_FILES {
      stage.inherit(&self.sums, &format!("{name}/{file}"))?;
    }
    stage.graph(&self.root.join(name), name, cost)?;
    Ok(cost)
  }

  fn link(&self, stage: &mut Stage, name: &str, bytes: u64) -> Result<()> {
    stage.inherit(&self.sums, name)?;
    stage.link(&self.root.join(name), name, bytes)
  }
}

fn attention_layout(info: &Value) -> Result<Option<String>> {
  match &info["attention_layout"] {
    Value::Null => Ok(None),
    Value::String(s) => Ok(Some(s.clone())),
    _ => Err("Invalid attention layout".into()),
  }
}

impl Stage<'_> {
  fn attention_layout(
    &self,
    layouts: &std::collections::BTreeSet<Option<String>>,
    capacity: u64,
    precision: &str,
  ) -> Result<()> {
    if layouts.is_empty() || (layouts.len() == 1 && layouts.contains(&None)) {
      return Ok(());
    }
    if layouts.len() != 1
      || !layouts.contains(&Some(REPEAT_KV.into()))
      || (capacity, precision) != (2048, "w6a16")
    {
      return Err("Inconsistent or unsupported E4B attention layout".into());
    }
    self.text("attention.tsv", format!("{REPEAT_KV}\n"))
  }

  fn rotary(&self, dir: &Path, capacity: u64, qwen: bool) -> Result<()> {
    let width = if qwen {
      QWEN35_ROTARY_WIDTH
    } else {
      GEMMA4_FULL_WIDTH
    };
    self.link(
      &dir.join("full_attention.f16"),
      "tables/full_attention.f16",
      capacity * width as u64 * 4,
    )?;
    if !qwen {
      self.link(
        &dir.join("sliding_attention.f16"),
        "tables/sliding_attention.f16",
        capacity * GEMMA4_SLIDING_WIDTH as u64 * 4,
      )?;
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests;
