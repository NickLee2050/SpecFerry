//! E4B readers share KV with the first 24 layers. Paired deployment accounts for
//! both graph banks, both PLE projections and the four shared vocabulary slices.
use super::*;
use specferry_inference::text::{
  rk1828::{e4b_layout, Precision, TextModel, TextProfile},
  E4B_PLE_WIDTH, E4B_PRODUCERS, GEMMA4_E4B,
};
use std::collections::BTreeSet;
use std::os::unix::fs::MetadataExt;

#[path = "../../../framework/models/gemma4/rk1828/placement.rs"]
mod placement;

type Budget = BTreeMap<String, u64>;

#[derive(Args)]
pub struct PackE4bBank {
  #[command(flatten)]
  paths: Paths,
  /// Decoder row count.
  #[arg(long)]
  rows: u64,
  #[arg(long, default_value_t = 128)]
  capacity: u64,
  #[arg(long,default_value="w4a16",value_parser=["w4a16","w6a16","w8a16"])]
  precision: String,
  #[arg(long, conflicts_with = "packed_producers")]
  packed: bool,
  /// Pack only KV producers. Keep reader ports separate.
  #[arg(long)]
  packed_producers: bool,
  /// Reuse verified E4B C128 heads, projection and embeddings.
  #[arg(long, requires = "rotary")]
  base: Option<PathBuf>,
  /// Rotary table directory for the target capacity.
  #[arg(long, requires = "base")]
  rotary: Option<PathBuf>,
  /// Check the combined plan with this packed M1 bank.
  #[arg(long)]
  paired_m1: Option<PathBuf>,
  /// Reuse the matching verified C512 M128 projection at C1024.
  #[arg(long)]
  ple_bank: Option<PathBuf>,
}

impl PackE4bBank {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    let inputs = [
      self.base.as_deref(),
      self.rotary.as_deref(),
      self.paired_m1.as_deref(),
      self.ple_bank.as_deref(),
    ];
    self.paths.package(&inputs, |stage| self.build(stage))
  }

  fn profile(&self) -> Result<TextProfile> {
    let profile = TextProfile::new(
      TextModel::Gemma4,
      self.capacity.try_into()?,
      &self.precision,
    )?;
    let rows = self.rows.try_into()?;
    let producers = profile.requires_packed_bank() && rows == 128 && self.packed_producers;
    let narrow = profile.requires_packed_bank() && rows == 1 && self.packed;
    if !e4b_layout(profile.capacity, rows, self.packed, self.packed_producers)
      || (profile.precision != Precision::W4A16 && !producers)
      || (self.paired_m1.is_some() && !producers)
      || (self.ple_bank.is_some() && !(producers && self.capacity == 1024))
      || (self.base.is_some() && !narrow)
    {
      return Err("Incompatible E4B capacity, precision, row count or bank layout".into());
    }
    Ok(profile)
  }

  fn info(&self, path: &Path) -> Result<Value> {
    let info = metadata(path)?;
    require(
      &info,
      json!({"model":"gemma4_text","precision":self.precision,
      "fixture":false,"cores":1,"rows":self.rows}),
      &path.display().to_string(),
    )?;
    Ok(info)
  }

  fn build(&self, stage: &mut Stage) -> Result<()> {
    let profile = self.profile()?;
    let mut costs = Vec::new();
    if let (Some(root), Some(rotary)) = (&self.base, &self.rotary) {
      let base = Base::open(root, |h, fixed| {
        let expected = TextProfile::new(TextModel::Gemma4, 128, "w4a16")?;
        if fixed || h != expected.header() {
          return Err("Expected a verified Gemma4-E4B C128 base".into());
        }
        Ok(DEFAULT_LIMITS)
      })?;
      for (card, name) in [
        (0, "ple"),
        (0, "head0"),
        (1, "head1"),
        (2, "head2"),
        (3, "head3"),
      ] {
        costs.push((name.to_string(), base.graph(stage, card, name)?));
      }
      let bytes = u64::from(GEMMA4_E4B.vocabulary) * 2;
      base.link(
        stage,
        "tables/embed_tokens.bf16",
        bytes * GEMMA4_E4B.hidden as u64,
      )?;
      base.link(
        stage,
        "tables/embed_tokens_per_layer.bf16",
        bytes * (GEMMA4_E4B.layers * E4B_PLE_WIDTH) as u64,
      )?;
      stage.rotary(rotary, self.capacity, false)?;
      stage.text("placement.tsv", format!("{}\n", profile.header()))?;
    }

    let mut layouts = BTreeSet::new();
    let dir = &self.paths.converted;
    for i in 0..GEMMA4_E4B.layers {
      let layer = format!("layer-{i:02}");
      let info = self.info(&dir.join(&layer).join("layer.json"))?;
      let spec = profile.model.family().layer(i)?;
      let owner = spec.owner;
      let layout = attention_layout(&info)?;
      let repeat = layout.as_deref() == Some(REPEAT_KV) && self.rows > 1;
      if i == owner || self.rows == 1 {
        layouts.insert(layout);
      } else if layout.is_some() {
        return Err("Shared multi-row readers must keep the full KV input".into());
      }
      let slots = if i == owner {
        self
          .capacity
          .checked_sub(self.rows * if repeat { 2 } else { 1 })
          .ok_or("Invalid KV rows")?
      } else {
        self.capacity
      };
      let packed = self.packed || (self.packed_producers && i == owner);
      require(
        &info,
        json!({"layer":i,"packed":packed,"capacity":self.capacity,
        "cache_owner":owner,"cache_shape":[1,spec.heads,slots,spec.width]}),
        &layer,
      )?;
      let name = format!("{layer}/attention");
      let ports = e4b_ports(packed, i != owner);
      let cost = stage.compiled(&dir.join(&name), &name, ports, Layout::Static)?;
      costs.push((name, cost));
    }
    stage.attention_layout(&layouts, self.capacity, &self.precision)?;
    if let Some(source) = &self.ple_bank {
      costs.push((
        "ple".into(),
        reuse_projection(source, stage, &self.precision)?,
      ));
    } else if self.rows > 1 {
      let mut ple = dir.join("ple");
      if !ple.try_exists()? {
        ple = dir.with_file_name(format!("ple{}", self.rows));
      }
      if self.info(&ple.join("part.json"))?["part"] != "ple" {
        return Err("Missing wide per-layer projection".into());
      }
      costs.push((
        "ple".into(),
        stage.compiled(&ple, "ple", PLE, Layout::Static)?,
      ));
    }
    stage.json("costs.json", Ordered(&costs))?;
    let kind = if self.packed_producers {
      "producers"
    } else if self.packed {
      "packed"
    } else {
      "separate"
    };
    stage.text(
      "bank.txt",
      format!("{} {} {kind}\n", profile.bank_id(), self.rows),
    )?;
    if let Some(narrow) = &self.paired_m1 {
      let mut entries = vec!["placement.tsv"];
      if narrow.join("bank.txt").try_exists()? {
        entries.extend(["bank.txt", "costs.json"]);
      } else {
        entries.push("plan.json");
      }
      if narrow.join("attention.tsv").try_exists()? {
        entries.push("attention.tsv");
      }
      manifest::verified(narrow, &entries)?;
      let pair = paired_plan(narrow, stage.root, None, None)?;
      stage.plan(pair.bytes_by_core, pair)?;
    }
    Ok(())
  }
}

#[cfg(test)]
#[path = "e4b_tests.rs"]
mod tests;

fn reuse_projection(source: &Path, stage: &mut Stage, precision: &str) -> Result<u64> {
  let sums = manifest::verified(source, &["bank.txt", "costs.json"])?;
  let id = TextProfile::new(TextModel::Gemma4, 512, precision)?.bank_id();
  let expected = format!("{id} 128 producers");
  if read(&source.join("bank.txt"))?.trim() != expected {
    return Err(format!("Expected {expected} for projection reuse").into());
  }
  let cost = metadata(&source.join("costs.json"))?["ple"]
    .as_u64()
    .ok_or("Missing projection cost")?;
  for file in GRAPH_FILES {
    stage.inherit(&sums, &format!("ple/{file}"))?;
  }
  stage.graph(&source.join("ple"), "ple", cost)?;
  Ok(cost)
}

#[derive(Serialize)]
struct Pair {
  bytes_by_graph: Costs,
  bytes_by_core: Usage,
  #[serde(serialize_with = "ordered_bindings")]
  placements: Vec<(String, (usize, usize))>,
  weight_bytes: u64,
}

fn ordered_bindings<S: serde::Serializer>(
  items: &[(String, (usize, usize))],
  s: S,
) -> std::result::Result<S::Ok, S::Error> {
  Ordered(items).serialize(s)
}

fn marker(dir: &Path) -> Result<Option<String>> {
  let path = dir.join("attention.tsv");
  Ok(if path.try_exists()? {
    Some(read(&path)?.trim().into())
  } else {
    None
  })
}

// Some archived pilots stored the base and reader overlays separately. A reader
// overlay may refer only to the same physical graph directories as the wide bank.
fn paired_plan(
  narrow: &Path,
  wide: &Path,
  base: Option<(&Path, &Budget)>,
  readers: Option<&Path>,
) -> Result<Pair> {
  let bank = read(&wide.join("bank.txt"))?;
  let profile = bank
    .split_whitespace()
    .next()
    .ok_or("Missing E4B wide profile")?;
  let deployment = TextProfile::parse(&format!("specferry-{profile}"))?;
  if !deployment.requires_packed_bank() {
    return Err("Expected a C512 or larger E4B bank".into());
  }
  let (capacity, precision) = (deployment.capacity, deployment.precision);
  let integrated = base.is_none() && !narrow.join("bank.txt").try_exists()?;
  match (marker(narrow)?, marker(wide)?) {
    (None, None) => (),
    (Some(a), Some(b))
      if a == REPEAT_KV
        && b == a
        && integrated
        && readers.is_none()
        && capacity == 2048
        && precision == Precision::W6A16 =>
    {
      ()
    }
    _ => return Err("Expected matching integrated E4B attention banks".into()),
  }
  let kind = if readers.is_some() {
    "128 packed"
  } else {
    "128 producers"
  };
  if bank.trim() != format!("{profile} {kind}") {
    return Err(format!("Expected {profile} {kind}").into());
  }
  if let Some(root) = readers {
    if read(&root.join("bank.txt"))?.trim() != format!("{profile} 128 separate") {
      return Err("Expected a matching separate reader bank".into());
    }
  }
  let single: Budget = if integrated {
    let cards: Vec<Budget> =
      serde_json::from_value(metadata(&narrow.join("plan.json"))?["bytes_by_graph"].take())?;
    cards.into_iter().flatten().collect()
  } else {
    if read(&narrow.join("bank.txt"))?.trim() != format!("{profile} 1 packed") {
      return Err("Expected a matching packed E4B M1 bank".into());
    }
    serde_json::from_str(&read(&narrow.join("costs.json"))?)?
  };
  let multi: Budget = serde_json::from_str(&read(&wide.join("costs.json"))?)?;
  let (root, heads) = base.unwrap_or((narrow, &single));
  let header = if integrated {
    deployment.m1_header()
  } else {
    deployment.header()
  };
  if read(&root.join("placement.tsv"))?.lines().next() != Some(header.as_str()) {
    return Err(format!("Expected a Gemma4-E4B C{capacity} base at matching precision").into());
  }

  let mut costs = Costs::default();
  let mut placements = Vec::new();
  let mut weight_bytes = 0;
  let mut add =
    |path: &Path, budget: &Budget, name: &str, card, core: u32, wide: bool| -> Result<()> {
      let key = if wide {
        format!("wide/{name}")
      } else {
        name.to_owned()
      };
      let &n = budget
        .get(name)
        .ok_or_else(|| format!("Missing budget for {key}"))?;
      let weight = weight_size(&path.join(name))?;
      if weight > n {
        return Err(format!("Invalid graph cost or weight size for {key}").into());
      }
      weight_bytes += weight;
      costs.add(card, &key, n);
      placements.push((key, (card, core as usize)));
      Ok(())
    };
  for i in 0..GEMMA4_E4B.layers {
    let name = format!("layer-{i:02}/attention");
    if let Some(other) = readers.filter(|_| i >= E4B_PRODUCERS) {
      let a = other.join(&name).metadata()?;
      let b = wide.join(&name).metadata()?;
      if (a.dev(), a.ino()) != (b.dev(), b.ino()) {
        return Err(format!("Reader does not match the budgeted graph for {name}").into());
      }
    }
    let card = i * 4 / GEMMA4_E4B.layers;
    let core = |wide| placement::core(i, wide, capacity, precision == Precision::W8A16);
    add(narrow, &single, &name, card, core(false), false)?;
    add(wide, &multi, &name, card, core(true), true)?;
  }
  add(root, heads, "ple", 0, placement::PLE_CORES[0], false)?;
  add(wide, &multi, "ple", 0, placement::PLE_CORES[1], true)?;
  for (card, core) in placement::HEAD_CORES.into_iter().enumerate() {
    add(root, heads, &format!("head{card}"), card, core, false)?;
  }
  let limits =
    if (capacity, precision) == (1024, Precision::W8A16) && integrated && readers.is_none() {
      EXTENDED_LIMITS
    } else {
      DEFAULT_LIMITS
    };
  let fixed = placements.iter().cloned().collect();
  let (_, plan) = costs.place(Some(&fixed), limits, false)?;
  Ok(Pair {
    bytes_by_graph: plan.bytes_by_graph,
    bytes_by_core: plan.bytes_by_core,
    placements,
    weight_bytes,
  })
}
