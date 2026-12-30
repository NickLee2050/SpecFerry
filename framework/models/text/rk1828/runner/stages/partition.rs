//! Keep the deployment unchanged when changing how many layers one worker owns.
use super::{OsStr, OsString, Placement, Result};

#[derive(Clone, Copy)]
pub(in super::super) struct Partition {
  pub cards: usize,
  pub stages_per_card: usize,
}

impl Partition {
  /// The six-shape experiment is a single forced-prompt route, never a
  /// generation or dialogue option. Comparison still verifies tracing and KV.
  pub(super) fn audit_options<'a>(
    action: &OsStr,
    options: &'a [OsString],
  ) -> Result<(bool, &'a [OsString])> {
    match options {
      [flag, rest @ ..] if flag == "--six-shape-stages" => {
        if action != "--audit-widths"
          || !matches!(rest, [key, route, ..]
            if key == "--compare-routes" && route == "m64-overlap-trim-refresh-short")
        {
          return Err("Six-shape stages require the M64 overlap short-history audit".into());
        }
        Ok((true, rest))
      }
      _ => Ok((false, options)),
    }
  }

  pub(super) fn parse<'a>(
    layers: usize,
    action: &OsStr,
    options: &'a [OsString],
  ) -> Result<(Option<Self>, &'a [OsString])> {
    let [key, count, rest @ ..] = options else {
      return Ok((None, options));
    };
    if key != "--stages-per-card" {
      return Ok((None, options));
    }
    if layers != 32 || (action != "--audit-widths" && action != "--generate-widths") {
      return Err("Partition tests require the original 32-layer width bank".into());
    }
    let stages_per_card = match count.to_str() {
      Some("1") => 1,
      Some("2") => 2,
      _ => return Err("Expected --stages-per-card 1 or 2".into()),
    };
    let (cards, rest) = match rest {
      [key, value, rest @ ..] if key == "--active-cards" => {
        let count = match value.to_str() {
          Some("1") => 1,
          Some("2") => 2,
          Some("4") => 4,
          _ => return Err("Expected --active-cards 1, 2 or 4".into()),
        };
        (count, rest)
      }
      [flag, ..] if flag == "--six-shape-stages" => {
        return Err("Six-shape stages require an explicit --active-cards count".into());
      }
      _ => (4, rest),
    };
    if cards != 4 && action != "--audit-widths" {
      return Err("Partial deployments can only audit forced prompts".into());
    }
    Ok((
      Some(Self {
        cards,
        stages_per_card,
      }),
      rest,
    ))
  }

  /// A row can be either a manifest name or the shared graph key without the width.
  pub(super) fn owner(self, item: &Placement<'_>) -> Result<usize> {
    let name = if item.name.starts_with('m') {
      item.name.split_once('/').ok_or("Invalid placement name")?.1
    } else {
      item.name
    };
    let layer = name
      .strip_prefix("layer-")
      .and_then(|s| s.split_once('/'))
      .ok_or("Missing layer in partition")?
      .0
      .parse::<usize>()?;
    if layer >= 32 || layer / 8 != item.card || item.core >= 8 {
      return Err("Invalid card or core for the requested layer".into());
    }
    Ok(layer / self.stage_layers())
  }

  pub(super) fn stage_layers(self) -> usize {
    8 / self.stages_per_card
  }

  /// Check the complete bank before opening *any* graph. Only M1 may share
  /// cores across owners. It runs after the wide pipeline has drained.
  pub(super) fn verify(self, plan: &[Placement<'_>]) -> Result<()> {
    let mut masks = [0u8; 8];
    for item in plan {
      if item.name.starts_with("m1/head") {
        continue;
      }
      let owner = self.owner(item)?;
      if !item.name.starts_with("m1/") {
        masks[owner] |= 1 << item.core;
      }
    }
    let used = self.stages_per_card * self.cards;
    if masks[..used].contains(&0) {
      return Err("Missing wide graphs in an active partition".into());
    }
    if self.stages_per_card == 2
      && masks[..used]
        .chunks_exact(2)
        .any(|pair| pair[0] & pair[1] != 0)
    {
      return Err("Concurrent stages cannot share a wide-graph core".into());
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn six_shape_stages_require_explicit_audit_and_one_short_route() {
    let mut args = [
      "--six-shape-stages",
      "--compare-routes",
      "m64-overlap-trim-refresh-short",
    ]
    .map(OsString::from);
    let audit = OsStr::new("--audit-widths");
    let implicit = ["--stages-per-card", "2", "--six-shape-stages"].map(OsString::from);
    assert!(Partition::parse(32, audit, &implicit).is_err());
    let (six, rest) = Partition::audit_options(audit, &args).unwrap();
    assert!(six);
    assert_eq!(rest, &args[1..]);
    assert!(!Partition::audit_options(audit, rest).unwrap().0);
    assert!(Partition::audit_options(OsStr::new("--generate-widths"), &args).is_err());
    args[2] = OsString::from("m64-overlap-trim-refresh");
    assert!(Partition::audit_options(audit, &args).is_err());
  }

  #[test]
  fn reject_shared_cores_and_wrong_devices_before_loading() {
    let split = Partition {
      cards: 1,
      stages_per_card: 2,
    };
    let make = |name, core| Placement {
      name,
      card: 0,
      core,
      ports: (1, 1),
    };
    let mut rows = [
      make("m64/layer-00/projection", 5),
      make("m64/layer-04/output", 7),
      make("m1/layer-04/output", 5),
    ];
    split.verify(&rows).unwrap();
    assert_eq!(split.owner(&make("layer-04/output", 7)).unwrap(), 1);
    rows[1].core = 5;
    assert!(split.verify(&rows).is_err());
    assert!(Partition {
      cards: 1,
      stages_per_card: 1
    }
    .verify(&rows)
    .is_ok());
    rows[1].card = 1;
    assert!(split.verify(&rows).is_err());
  }

  #[test]
  fn partial_generation_never_opens_the_output_heads() {
    let opts = ["--stages-per-card", "2", "--active-cards", "2"].map(OsString::from);
    assert!(Partition::parse(32, OsStr::new("--generate-widths"), &opts).is_err());
    assert!(Partition::parse(8, OsStr::new("--audit-widths"), &opts).is_err());
    let (part, rest) = Partition::parse(32, OsStr::new("--audit-widths"), &opts).unwrap();
    assert!(rest.is_empty());
    let part = part.unwrap();
    assert_eq!((part.cards, part.stage_layers()), (2, 4));
  }
}
