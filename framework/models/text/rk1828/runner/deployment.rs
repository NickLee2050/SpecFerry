//! Parse each deployment once. Validate the complete bank before selecting graphs.
use specferry_rk1828::graph::Graph;
use specferry_rk1828::runtime::{
  package::{numbers, open, FOUR_CARD_ORDER},
  Result,
};
use specferry_rk1828::text::profile::TextProfile;
use specferry_rk1828::text::qwen::Handoff;
use specferry_rk1828::text::TextModel;
use std::collections::BTreeMap;
use std::path::Path;
use std::str::Lines;

fn expected_graphs(
  model: TextModel,
  layers: usize,
  widths: Option<&[usize]>,
  grouped: bool,
) -> BTreeMap<String, (u32, u32)> {
  let mut expected = BTreeMap::new();
  if model == TextModel::Gemma4 {
    expected.insert("ple".into(), (2, 1));
  }
  for &m in widths.unwrap_or(&[1]) {
    let prefix = if widths.is_some() {
      format!("m{m}/")
    } else {
      String::new()
    };
    for index in 0..layers {
      // Small Qwen runs this layer once per token, even in a wide bank.
      if model == TextModel::Qwen35Small && index == 8 && m > 1 {
        continue;
      }
      let name = format!("{prefix}layer-{index:02}");
      let ports = match model {
        TextModel::Gemma4 => (7, if index < 24 { 3 } else { 1 }),
        TextModel::Qwen35 | TextModel::Qwen35Small if index % 4 != 3 => {
          expected.insert(format!("{name}/projection"), (1, 1));
          expected.insert(format!("{name}/output"), (2, 1));
          continue;
        }
        _ => (6, 3),
      };
      expected.insert(
        format!("{name}/attention"),
        if grouped { (2, 1) } else { ports },
      );
    }
    if m == 1 && layers == model.layer_count() {
      for part in 0..4 {
        expected.insert(format!("{prefix}head{part}"), (1, 1));
      }
    }
  }
  expected
}

pub(super) fn short_widths(widths: &[usize]) -> bool {
  matches!(
    widths,
    [1, 32, 64]
      | [1, 16, 32, 64]
      | [1, 32, 64, 128]
      | [1, 16, 32, 64, 128]
      | [1, 8, 16, 32, 64, 128]
  )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Placement<'a> {
  pub name: &'a str,
  pub card: usize,
  pub core: u32,
  pub ports: (u32, u32),
}

impl<'a> Placement<'a> {
  fn new(name: &'a str, card: usize, core: u32, ports: (u32, u32)) -> Self {
    Self {
      name,
      card,
      core,
      ports,
    }
  }

  pub(super) fn open(&self, root: &Path) -> Result<Graph> {
    let (inputs, outputs) = self.ports;
    open(
      root,
      self.name,
      FOUR_CARD_ORDER[self.card],
      inputs,
      outputs,
      self.core,
    )
  }
}

/// Every shape of a shared graph must have the same device, core and ports.
pub(super) fn shared_shapes<'a>(
  plan: &[Placement<'a>],
) -> Result<BTreeMap<&'a str, (Placement<'a>, usize)>> {
  let mut shared = BTreeMap::new();
  for &item in plan {
    if item.name.starts_with("m1/") {
      continue;
    }
    let (_, name) = item
      .name
      .split_once('/')
      .ok_or("Missing dynamic graph key")?;
    let graph = Placement { name, ..item };
    let (target, count) = shared.entry(name).or_insert((graph, 0));
    if *target != graph {
      return Err("Inconsistent multi-shape placement".into());
    }
    *count += 1;
  }
  Ok(shared)
}

pub(super) struct Manifest<'a> {
  pub profile: TextProfile,
  entries: Lines<'a>,
}

impl<'a> Manifest<'a> {
  pub(super) fn parse(text: &'a str) -> Result<Self> {
    let mut entries = text.lines();
    let header = entries.next().ok_or("Missing deployment header")?;
    let packed = header.strip_suffix(" packed-m1");
    let profile = TextProfile::parse(packed.unwrap_or(header))?;
    if profile.requires_packed_bank() != packed.is_some() {
      return Err(
        "Only a standalone E4B bank at C512 or larger requires the packed-m1 layout".into(),
      );
    }

    Ok(Self { profile, entries })
  }

  pub(super) fn has_heads(&self) -> bool {
    self.entries.clone().any(|line| line.starts_with("m1/head"))
  }

  pub(super) fn single(self, layout: Option<&str>) -> Result<Vec<Placement<'a>>> {
    let profile = self.profile;
    let grouped = profile.requires_packed_bank() || layout.is_some();
    let expected = expected_graphs(profile.model, profile.model.layer_count(), None, grouped);
    let plan = self.placements(expected, false)?;
    if let Some(layout) = layout {
      let supported = match profile.model {
        TextModel::Qwen35 | TextModel::Qwen35Small => matches!(profile.capacity, 512 | 1024 | 2048),
        TextModel::Gemma4Moe => profile.capacity == 512,
        _ => false,
      };
      if !supported || layout.trim() != format!("grouped-c{}", profile.capacity) {
        return Err("Unsupported grouped attention deployment".into());
      }
    }
    Ok(plan)
  }

  pub(super) fn rows(mut self, layers: usize) -> Result<(Vec<usize>, Vec<Placement<'a>>)> {
    let profile = self.profile;
    if !matches!(profile.model, TextModel::Qwen35 | TextModel::Qwen35Small)
      || (layers != 4
        && !(layers == 8 && profile.model == TextModel::Qwen35)
        && layers != profile.model.layer_count())
      || profile.capacity < 512
    {
      return Err("Expected Qwen3.5 row profiles".into());
    }
    let widths = numbers::<usize>(self.entries.next().ok_or("Missing Qwen widths")?)?;
    let short = short_widths(&widths) && profile.capacity == 2048;
    if !short && !matches!(widths.as_slice(), [1, 32 | 64 | 128] | [1, 64, 128]) {
      return Err("Expected M1 and at least one wide bank".into());
    }
    if profile.model == TextModel::Qwen35Small && widths != [1, 64] {
      return Err("The small Qwen row bank uses M1 and M64".into());
    }

    let expected = expected_graphs(profile.model, layers, Some(&widths), true);
    Ok((widths, self.placements(expected, true)?))
  }

  fn placements(
    self,
    mut expected: BTreeMap<String, (u32, u32)>,
    rows: bool,
  ) -> Result<Vec<Placement<'a>>> {
    let (missing, invalid, unexpected, incomplete) = if rows {
      (
        "Missing graph name",
        "Invalid Qwen row placement",
        "Unexpected Qwen row graph",
        "Incomplete Qwen row package",
      )
    } else {
      (
        "Missing graph",
        "Invalid graph placement",
        "Duplicate or unexpected graph",
        "Incomplete graph set",
      )
    };
    let mut plan = Vec::with_capacity(expected.len());
    for line in self.entries {
      let mut fields = line.split('\t');
      let name = fields.next().ok_or(missing)?;
      let card: usize = fields.next().ok_or("Missing card")?.parse()?;
      let core: u32 = fields.next().ok_or("Missing core")?.parse()?;
      if fields.next().is_some() || card >= FOUR_CARD_ORDER.len() || core >= 8 {
        return Err(invalid.into());
      }
      plan.push(Placement::new(
        name,
        card,
        core,
        expected.remove(name).ok_or(unexpected)?,
      ));
    }
    if !expected.is_empty() {
      return Err(incomplete.into());
    }
    Ok(plan)
  }
}

pub(super) fn check_owners(plan: &[Placement<'_>], layers: usize) -> Result<()> {
  let span = match layers {
    4 | 8 => 4,
    32 => 8,
    _ => return Err("Expected one or two groups of four, or four groups of eight".into()),
  };

  for graph in plan {
    let key = graph.name;
    let (name, rows) = match key.split_once('/') {
      Some((prefix, name)) if prefix.starts_with('m') => (name, true),
      _ => (key, false),
    };
    let owner = if let Some(layer) = name.strip_prefix("layer-") {
      layer
        .split_once('/')
        .ok_or("Invalid layer")?
        .0
        .parse::<usize>()?
        / span
    } else {
      name
        .strip_prefix("head")
        .ok_or("Unexpected pipeline graph")?
        .parse()?
    };
    if owner != graph.card {
      if rows {
        return Err(format!("Mismatched owner for {key}, expected card {owner}").into());
      }
      return Err(format!("Unexpected pipeline owner of {name}").into());
    }
  }
  Ok(())
}

/// A producer may lend its output only to consumers on the same card and core.
pub(super) fn check_handoff(plan: &[Placement<'_>], layers: usize, mode: Handoff) -> Result<()> {
  if mode == Handoff::Separate {
    return Ok(());
  }
  let by_name: BTreeMap<_, _> = plan.iter().map(|g| (g.name, (g.card, g.core))).collect();
  for width in mode.shared_widths() {
    let prefix = format!("m{width}/");
    if mode == Handoff::AdjacentShort && !by_name.keys().any(|key| key.starts_with(&prefix)) {
      continue;
    }
    for start in (0..layers).step_by(4) {
      let mut owner = None;
      for layer in start..start + 3 {
        if !mode.borrows_previous(layer) {
          owner = None;
        }
        for part in ["projection", "output"] {
          let key = format!("m{width}/layer-{layer:02}/{part}");
          let &(card, core) = by_name
            .get(key.as_str())
            .ok_or("Missing wide DeltaNet graph")?;
          if *owner.get_or_insert((card, core)) != (card, core) {
            return Err(format!("Incompatible sharing placement for {key}").into());
          }
        }
      }
    }
  }
  Ok(())
}

/// Stage workers own graph names. A local decoder can borrow them from the manifest.
pub(super) fn open_graphs<'a, K: From<&'a str> + Ord>(
  root: &Path,
  plan: &[Placement<'a>],
  select: impl Fn(&Placement<'a>) -> bool,
) -> Result<BTreeMap<K, Graph>> {
  let mut graphs = BTreeMap::new();
  for item in plan {
    if select(item) {
      graphs.insert(K::from(item.name), item.open(root)?);
    }
  }
  Ok(graphs)
}

/// Drop the decoder and all borrowed tensors before closing graphs. Keep both
/// failures when an unsuccessful request is followed by an SDK release error.
pub(super) fn with_graphs<K, T>(
  graphs: BTreeMap<K, Graph>,
  run: impl FnOnce(&BTreeMap<K, Graph>) -> Result<T>,
) -> Result<T> {
  let mut result = run(&graphs);
  for graph in graphs.into_values() {
    result = release_result(result, graph.close());
  }
  result
}

fn release_result<T>(run: Result<T>, release: std::result::Result<(), String>) -> Result<T> {
  match (run, release) {
    (result, Ok(())) => result,
    (Ok(_), Err(error)) => Err(error.into()),
    (Err(run), Err(error)) => Err(format!("{run}; graph release failed: {error}").into()),
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use specferry_rk1828::runtime::generation::{GenerationPolicy, Mode};

  fn ports(model: TextModel) -> BTreeMap<String, (u32, u32)> {
    expected_graphs(model, model.layer_count(), None, false)
  }
  #[test]
  fn shared_graph_counts_only_matching_wide_shapes() {
    let mut plan = [
      Placement::new("m1/layer-00/output", 1, 4, (2, 1)),
      Placement::new("m64/layer-00/output", 0, 2, (2, 1)),
      Placement::new("m128/layer-00/output", 0, 2, (2, 1)),
    ];
    let shared = shared_shapes(&plan).unwrap();
    assert_eq!(shared.len(), 1);
    assert_eq!(shared["layer-00/output"].1, 2);
    plan[2].core = 3;
    assert!(shared_shapes(&plan).is_err());
    plan[2].core = 2;
    plan[2].ports = (1, 1);
    assert!(shared_shapes(&plan).is_err());
    plan[2].ports = (2, 1);
    plan[2].card = 1;
    assert!(shared_shapes(&plan).is_err());
  }

  #[test]
  fn release_failure_keeps_the_original_request_error() {
    assert!(release_result(Ok(()), Ok(())).is_ok());
    let first = release_result::<()>(Err("request".into()), Ok(()));
    assert_eq!(first.as_ref().unwrap_err().to_string(), "request");
    let both = release_result(first, Err("close".into()));
    assert_eq!(
      both.unwrap_err().to_string(),
      "request; graph release failed: close"
    );
    assert_eq!(
      release_result(Ok(()), Err("close".into()))
        .unwrap_err()
        .to_string(),
      "close"
    );
  }

  #[test]
  fn both_manifest_formats_reject_out_of_range_and_extra_fields() {
    for invalid in ["4\t0", "0\t8", "0\t1\t0"] {
      let header = "specferry-qwen35-9b-c512-w4a16-v1";
      for (text, rows) in [
        (format!("{header}\nhead0\t{invalid}\n"), false),
        (format!("{header}\n1 64\nm1/head0\t{invalid}\n"), true),
      ] {
        let parsed = Manifest::parse(&text).unwrap();
        let err = if rows {
          parsed.rows(32).unwrap_err()
        } else {
          parsed.single(None).unwrap_err()
        };
        assert!(err.to_string().ends_with("placement"));
      }
    }
  }

  #[test]
  fn grouped_layout_changes_only_supported_attention_ports() {
    for name in ["qwen35-9b", "gemma4-14b-a4b"] {
      let mut text = format!("specferry-{name}-c512-w4a16-v1\n");
      let expected = ports(Manifest::parse(&text).unwrap().profile.model);
      for key in expected.keys() {
        text.push_str(&format!("{key}\t0\t1\n"));
      }
      for graph in Manifest::parse(&text).unwrap().single(None).unwrap() {
        assert_eq!(graph.ports, expected[graph.name]);
      }
      for Placement {
        name: key,
        ports: (inputs, outputs),
        ..
      } in Manifest::parse(&text)
        .unwrap()
        .single(Some("grouped-c512\n"))
        .unwrap()
      {
        let counts = if key.ends_with("/attention") {
          (2, 1)
        } else {
          expected[key]
        };
        assert_eq!((inputs, outputs), counts);
      }
      assert!(Manifest::parse(&text)
        .unwrap()
        .single(Some("unknown"))
        .is_err());
      assert!(Manifest::parse(&text.replace("c512", "c1024"))
        .unwrap()
        .single(Some("grouped-c512"))
        .is_err());
    }
  }

  #[test]
  fn pipeline_checks_layer_and_head_ownership() {
    let mut plan = [
      Placement::new("layer-07/attention", 0, 0, (6, 3)),
      Placement::new("layer-08/output", 1, 0, (2, 1)),
      Placement::new("head3", 3, 0, (1, 1)),
    ];
    assert!(check_owners(&plan, 32).is_ok());
    plan[1].card = 0;
    assert!(check_owners(&plan, 32).is_err());
  }

  #[test]
  fn small_row_bank_keeps_layer_eight_and_vocabulary_serial() {
    let mut text = String::from("specferry-qwen35-0.8b-c2048-w6a16-v1\n1 64\n");
    for name in ports(TextModel::Qwen35Small).keys() {
      text.push_str(&format!("m1/{name}\t0\t0\n"));
      if name.starts_with("layer-") && !name.starts_with("layer-08/") {
        text.push_str(&format!("m64/{name}\t0\t0\n"));
      }
    }
    assert_eq!(
      Manifest::parse(&text).unwrap().rows(24).unwrap().1.len(),
      86
    );
    assert!(Manifest::parse(&text).unwrap().rows(32).is_err());
    text.push_str("m64/layer-08/output\t0\t0\n");
    assert!(Manifest::parse(&text).unwrap().rows(24).is_err());
  }

  #[test]
  fn four_layer_qwen_bank_can_use_32_rows() {
    let mut text = String::from("specferry-qwen35-9b-c512-w6a16-v1\n1 32\n");
    for name in ports(TextModel::Qwen35).keys() {
      if let Some(layer) = name.strip_prefix("layer-") {
        if layer[..2].parse::<usize>().unwrap() < 4 {
          for width in [1, 32] {
            text.push_str(&format!("m{width}/{name}\t0\t0\n"));
          }
        }
      }
    }
    assert_eq!(Manifest::parse(&text).unwrap().rows(4).unwrap().1.len(), 14);
    assert!(Manifest::parse(&text).unwrap().rows(32).is_err());
    assert!(Manifest::parse(&text.replace("1 32", "1 36"))
      .unwrap()
      .rows(4)
      .is_err());
  }

  #[test]
  fn qwen35_dense_plan() {
    let graphs = ports(TextModel::Qwen35);
    assert_eq!(graphs.len(), 60);
    assert_eq!(graphs["layer-30/projection"], (1, 1));
    assert_eq!(graphs["layer-30/output"], (2, 1));
    assert_eq!(graphs["layer-31/attention"], (6, 3));
    for capacity in [128, 512, 1024, 2048] {
      let mut plan = format!("specferry-qwen35-9b-c{capacity}-w4a16-v1\n");
      for name in graphs.keys() {
        plan.push_str(&format!("{name}\t1\t2\n"));
      }
      assert_eq!(
        Manifest::parse(&plan).unwrap().single(None).unwrap().len(),
        60
      );
      let compiled = Manifest::parse(&plan).unwrap().profile.capacity;
      assert_eq!(compiled, capacity);
      let policy = GenerationPolicy::new(248320, &[248046, 248044], compiled).unwrap();
      let ids = vec![1; 496];
      assert_eq!(
        policy.validate(&ids, Mode::Generate(16)).is_ok(),
        capacity >= 512
      );
    }
    assert!(Manifest::parse("specferry-qwen35-9b-c4096-w4a16-v1").is_err());
    assert!(Manifest::parse("specferry-unknown-c128-w4a16-v1").is_err());
  }

  #[test]
  fn packed_m1_requires_the_explicit_e4b_layout() {
    let mut text = String::from("specferry-gemma4-e4b-c512-w6a16-v1 packed-m1\n");
    for name in ports(TextModel::Gemma4).keys() {
      text.push_str(&format!("{name}\t0\t1\n"));
    }
    for Placement {
      name,
      ports: (inputs, outputs),
      ..
    } in Manifest::parse(&text).unwrap().single(None).unwrap()
    {
      if name.ends_with("/attention") {
        assert_eq!((inputs, outputs), (2, 1));
      }
    }
    assert!(Manifest::parse(&text.replace(" packed-m1", "")).is_err());
    assert!(Manifest::parse(&text.replace("e4b", "12b")).is_err());
  }

  #[test]
  fn gemma_precision_is_part_of_the_deployment() {
    for precision in ["w4a16", "w6a16", "w8a16"] {
      let header = format!("specferry-gemma4-14b-a4b-c512-{precision}-v1");
      let profile = Manifest::parse(&header).unwrap().profile;
      assert!(matches!(profile.model, TextModel::Gemma4Moe));
      assert_eq!(profile.capacity, 512);
      assert_eq!(profile.precision.label(), precision.to_uppercase());
    }
    assert!(Manifest::parse("specferry-gemma4-12b-c128-w8a16-v1").is_err());
  }

  #[test]
  fn gemma_graph_sets() {
    let e4b = ports(TextModel::Gemma4);
    assert_eq!(e4b.len(), 47);
    assert_eq!(e4b["layer-24/attention"], (7, 1));
    let dense = ports(
      Manifest::parse("specferry-gemma4-12b-c512-w4a16-v1")
        .unwrap()
        .profile
        .model,
    );
    assert_eq!(dense.len(), 52);
    assert_eq!(dense["layer-47/attention"], (6, 3));
    let moe = ports(
      Manifest::parse("specferry-gemma4-14b-a4b-c512-w4a16-v1")
        .unwrap()
        .profile
        .model,
    );
    assert_eq!(moe.len(), 34);
    assert_eq!(moe["layer-24/attention"], (6, 3));
  }

  #[test]
  fn require_exact_plan_before_device_open() {
    let mut text = String::from("specferry-qwen35-9b-c128-w4a16-v1\n");
    assert!(Manifest::parse(&text).unwrap().single(None).is_err());
    for name in ports(TextModel::Qwen35).keys() {
      text.push_str(&format!("{name}\t0\t1\n"));
    }
    assert_eq!(
      Manifest::parse(&text).unwrap().single(None).unwrap().len(),
      60
    );
    assert!(Manifest::parse(&text.replacen("\t1\n", "\t8\n", 1))
      .unwrap()
      .single(None)
      .is_err());
    text.push_str("head0\t0\t1\n");
    assert!(Manifest::parse(&text).unwrap().single(None).is_err());
  }

  #[test]
  fn adjacent_handoff_needs_one_core_for_the_whole_chain() {
    let mut plan = [
      Placement::new("m128/layer-00/projection", 0, 2, (1, 1)),
      Placement::new("m128/layer-00/output", 0, 2, (2, 1)),
      Placement::new("m128/layer-01/projection", 0, 2, (1, 1)),
      Placement::new("m128/layer-01/output", 0, 2, (2, 1)),
      Placement::new("m128/layer-02/projection", 0, 2, (1, 1)),
      Placement::new("m128/layer-02/output", 0, 2, (2, 1)),
      Placement::new("m64/layer-00/projection", 0, 6, (1, 1)),
      Placement::new("m64/layer-00/output", 0, 6, (2, 1)),
      Placement::new("m64/layer-01/projection", 0, 6, (1, 1)),
      Placement::new("m64/layer-01/output", 0, 6, (2, 1)),
      Placement::new("m64/layer-02/projection", 0, 6, (1, 1)),
      Placement::new("m64/layer-02/output", 0, 6, (2, 1)),
    ];
    assert!(check_handoff(&plan[..6], 4, Handoff::Adjacent).is_ok());
    assert!(check_handoff(&plan[..6], 4, Handoff::Adjacent64).is_err());
    assert!(check_handoff(&plan, 4, Handoff::Adjacent64).is_ok());
    plan[8].card = 1;
    assert!(check_handoff(&plan, 4, Handoff::Adjacent64).is_err());
    plan[8].card = 0;
    plan[8].core = 5;
    assert!(check_handoff(&plan, 4, Handoff::Adjacent64).is_err());
    assert!(check_handoff(&plan, 4, Handoff::Adjacent).is_ok());
    plan[4].core = 1;
    assert!(check_handoff(&plan, 4, Handoff::Residual).is_err());
    assert!(check_handoff(&plan, 4, Handoff::Pairs).is_err());
    plan[5].core = 1;
    assert!(check_handoff(&plan, 4, Handoff::Residual).is_ok());
    assert!(check_handoff(&plan, 4, Handoff::Adjacent).is_err());
    assert!(check_handoff(&plan, 4, Handoff::Pairs).is_ok());
    plan[2].core = 1;
    plan[3].core = 1;
    assert!(check_handoff(&plan, 4, Handoff::Pairs).is_err());
  }

  #[test]
  fn staged_banks_require_whole_layers_on_the_same_card() {
    let partial = [
      Placement::new("m128/layer-03/attention", 0, 0, (2, 1)),
      Placement::new("m1/layer-04/output", 1, 3, (2, 1)),
    ];
    assert!(check_owners(&partial, 8).is_ok());
    assert!(check_owners(&partial, 32).is_err());
    assert!(check_owners(&[Placement::new("m1/head3", 3, 7, (1, 1))], 32).is_ok());
    assert!(check_owners(&[Placement::new("m1/head0", 3, 7, (1, 1))], 32).is_err());
  }
}
