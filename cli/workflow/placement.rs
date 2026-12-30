//! Static placement of independent single-core graphs. No package loading or device access.
use super::error;
use crate::common::{Query, Report};
use serde::Deserialize;
use serde_json::json;
use std::{
  cmp::Reverse,
  collections::{BTreeMap, BTreeSet},
  fs,
  path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
  cards: Vec<Card>,
  graphs: Vec<Graph>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Card {
  bytes: u64,
  cores: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Graph {
  name: String,
  bytes: u64,
  pin: Option<(usize, usize)>,
}

pub(super) fn plan(path: &Path) -> Query<Report> {
  assign(serde_json::from_slice(&fs::read(path).map_err(error)?).map_err(error)?)
}

type Slot = (usize, usize);

// Two nearly full cores can still accommodate a graph after exchanging unequal
// residents. Only change the placement if the whole exchange is feasible.
fn exchange(
  cards: &mut [Card],
  placed: &[Graph],
  slots: &mut [Slot],
  required: u64,
) -> Option<Slot> {
  for (a, large) in placed.iter().enumerate().filter(|(_, g)| g.pin.is_none()) {
    let (i, x) = slots[a];
    for (b, small) in placed.iter().enumerate() {
      let (j, y) = slots[b];
      if small.pin.is_some() || large.bytes <= small.bytes || (i, x) == (j, y) {
        continue;
      }
      let delta = large.bytes - small.bytes;
      if cards[i].cores[x] + delta < required || cards[j].cores[y] < delta {
        continue;
      }
      if i == j {
        if cards[i].bytes < required {
          continue;
        }
      } else {
        if cards[i].bytes + delta < required || cards[j].bytes < delta {
          continue;
        }
        cards[i].bytes += delta;
        cards[j].bytes -= delta;
      }
      cards[i].cores[x] += delta;
      cards[j].cores[y] -= delta;
      slots.swap(a, b);
      return Some((i, x));
    }
  }
  None
}

fn fit(
  cards: &mut [Card],
  graphs: &mut [Graph],
  allow_exchange: bool,
) -> Query<(Vec<Slot>, usize)> {
  if graphs.is_empty() || cards.is_empty() || cards.iter().any(|c| c.cores.is_empty()) {
    return Err("Expected graphs and nonempty card/core budgets in bytes".into());
  }
  let mut names = BTreeSet::new();
  if graphs.iter().any(|g| {
    g.bytes == 0
      || g.name.is_empty()
      || g.name.chars().any(char::is_whitespace)
      || !names.insert(&g.name)
  }) {
    return Err("Expected unique graph names and positive graph costs in bytes".into());
  }
  // Reserve fixed bindings first. For ties prefer the card with more free aggregate memory.
  graphs.sort_by_key(|g| (g.pin.is_none(), Reverse(g.bytes)));
  let mut slots = Vec::with_capacity(graphs.len());
  let mut exchanges = 0usize;
  for (index, g) in graphs.iter().enumerate() {
    let (card, core) = cards
      .iter()
      .enumerate()
      .filter(|(_, card)| card.bytes >= g.bytes)
      .flat_map(|(i, card)| {
        card
          .cores
          .iter()
          .enumerate()
          .map(move |(j, &bytes)| ((i, j), (bytes, card.bytes)))
      })
      .filter(|(slot, (free, _))| *free >= g.bytes && g.pin.is_none_or(|p| p == *slot))
      .max_by_key(|(slot, headroom)| (*headroom, Reverse(*slot)))
      .map(|(slot, _)| slot)
      .or_else(|| {
        if !allow_exchange || g.pin.is_some() {
          return None;
        }
        let slot = exchange(cards, &graphs[..index], &mut slots, g.bytes)?;
        exchanges += 1;
        Some(slot)
      })
      .ok_or_else(|| {
        format!(
          "Greedy placement could not fit {} ({} bytes, pin {:?})",
          g.name, g.bytes, g.pin
        )
      })?;
    cards[card].bytes -= g.bytes;
    cards[card].cores[core] -= g.bytes;
    slots.push((card, core));
  }
  Ok((slots, exchanges))
}

fn assign(
  Request {
    mut cards,
    mut graphs,
  }: Request,
) -> Query<Report> {
  let (slots, exchanges) = fit(&mut cards, &mut graphs, true)?;
  let mut report = Report::new(&["name", "card", "core", "bytes"]);
  for (g, (card, core)) in graphs.iter().zip(slots) {
    report
      .rows
      .push(json!({"name":g.name,"card":card,"core":core,"bytes":g.bytes}));
  }
  report.summary = json!({
    "graphs":report.rows.len(),
    "exchanges":exchanges,
    "free_card_bytes":cards.iter().map(|c| c.bytes).collect::<Vec<_>>(),
    "free_core_bytes":cards.iter().map(|c| &c.cores).collect::<Vec<_>>(),
    "estimate":true,
  });
  Ok(report)
}

pub(crate) type Bindings = BTreeMap<String, (usize, usize)>;
pub(crate) type Usage = [[u64; 8]; 4];
pub(crate) const MIB: u64 = 1 << 20;

/// The package format fixes a card per graph. Preserve input order for equal costs and
/// never exchange bindings to make a failed legacy plan fit.
pub(crate) fn grouped(
  costs: &[Vec<(String, u64)>; 4],
  fixed: Option<&Bindings>,
  core_mib: u64,
  card_mib: u64,
) -> Query<(Bindings, Usage)> {
  let mut placement = Bindings::new();
  let mut usage = [[0; 8]; 4];
  // Both limits are exclusive, including the reserved 768 MiB per card.
  let limit = |mib: u64| mib.checked_mul(MIB).and_then(|n| n.checked_sub(1));
  let core_limit = limit(core_mib).ok_or("Invalid core budget")?;
  let card_limit = card_mib
    .checked_sub(768)
    .and_then(limit)
    .ok_or("Invalid card budget")?;
  for (card, items) in costs.iter().enumerate() {
    let mut graphs = Vec::with_capacity(items.len());
    for (name, bytes) in items {
      let pin = if let Some(plan) = fixed {
        let &(owner, core) = plan
          .get(name)
          .ok_or_else(|| format!("Missing binding: {name}"))?;
        if owner != card || core >= 8 {
          return Err(format!("Invalid placement for {name} on card {card}"));
        }
        Some((0, core))
      } else {
        None
      };
      graphs.push(Graph {
        name: name.clone(),
        bytes: *bytes,
        pin,
      });
    }
    let mut group = [Card {
      bytes: card_limit,
      cores: vec![core_limit; 8],
    }];
    let (slots, _) = fit(&mut group, &mut graphs, false)
      .map_err(|e| format!("Card {card} plan exceeds budget or is invalid: {e}"))?;
    for (g, (_, core)) in graphs.into_iter().zip(slots) {
      usage[card][core] += g.bytes;
      if placement.insert(g.name, (card, core)).is_some() {
        return Err("Duplicate graph across card groups".into());
      }
    }
  }
  if fixed.is_some_and(|p| p.len() != placement.len()) {
    return Err("Graph count differs from the placement".into());
  }
  Ok((placement, usage))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn exchange_updates_both_limits_and_preserves_pins() {
    let mut request = json!({
      "cards":[{"bytes":10,"cores":[10]},{"bytes":10,"cores":[10]}],
      "graphs":[{"name":"a","bytes":6},{"name":"b","bytes":5},
                {"name":"c","bytes":4},{"name":"d","bytes":3},{"name":"e","bytes":2}]
    });
    let solve = |v: &serde_json::Value| assign(serde_json::from_value(v.clone()).unwrap());
    let r = solve(&request).unwrap();
    assert_eq!(r.summary["exchanges"], 1);
    assert_eq!(r.rows[0]["card"], 1);
    assert_eq!(r.summary["free_card_bytes"], json!([0, 0]));
    assert_eq!(r.summary["free_core_bytes"], json!([[0], [0]]));
    request["cards"] = json!([{"bytes":20,"cores":[10,10]}]);
    assert_eq!(
      solve(&request).unwrap().summary["free_card_bytes"],
      json!([0])
    );
    request["cards"][0]["bytes"] = json!(19);
    assert!(solve(&request).is_err());
    request["cards"][0]["bytes"] = json!(20);
    request["graphs"][0]["pin"] = json!([0, 0]);
    request["graphs"][3]["pin"] = json!([0, 0]);
    assert!(solve(&request).is_err());
  }

  #[test]
  fn pins_and_both_limits_apply_before_unbound_graphs() {
    let make = |bytes| {
      serde_json::from_value(json!({
        "cards":[{"bytes":9,"cores":[5,5]},{"bytes":4,"cores":[8,2]}],
        "graphs":[{"name":"free","bytes":bytes},{"name":"pin","bytes":4,"pin":[0,1]},
                  {"name":"another","bytes":4}]
      }))
      .unwrap()
    };
    let r = assign(make(5)).unwrap();
    assert_eq!(r.rows[1]["card"], 0);
    assert_eq!(r.rows[1]["core"], 0);
    assert_eq!(r.summary["free_card_bytes"], json!([0, 0]));
    assert!(assign(make(6)).is_err());
    let mut duplicate = make(5);
    duplicate.graphs[0].name = "pin".into();
    assert!(assign(duplicate).is_err());
  }
}
