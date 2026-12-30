//! Local RK1828 graph replays. Only pass 2 records counters; do not average it into passes 1/3.
use super::{json, BTreeMap, Query, Report, Value};
use std::str::FromStr;

struct Fields<'a>(BTreeMap<&'a str, &'a str>);

impl<'a> Fields<'a> {
  fn parse(line: &'a str) -> Query<Self> {
    let mut values = BTreeMap::new();
    for field in line.split_whitespace() {
      let (key, value) = field
        .split_once('=')
        .ok_or("Malformed graph replay field")?;
      if value.is_empty() || values.insert(key, value).is_some() {
        return Err(format!("Missing or duplicate graph replay field {key}"));
      }
    }
    Ok(Self(values))
  }

  fn get(&self, key: &str) -> Query<&'a str> {
    self
      .0
      .get(key)
      .copied()
      .ok_or_else(|| format!("Missing {key}"))
  }

  fn read<T: FromStr>(&self, key: &str) -> Query<T> {
    self.get(key)?.parse().map_err(|_| format!("Invalid {key}"))
  }

  fn tensor(&self, row: &mut Value) -> Query<()> {
    let name = self.get("tensor")?;
    if !matches!(name, "hidden" | "projection") || !row[name].is_null() {
      return Err(format!("Unexpected or duplicate tensor {name}"));
    }
    let diff = self.read::<u64>("diff")?;
    let bad = self.read::<u64>("bad")?;
    let max = super::super::finite(self.get("max")?)?;
    let rel = super::super::finite(self.get("rel_l2")?)?;
    let first = match self.get("first_bad")? {
      "None" if bad == 0 => None,
      s if bad > 0 => Some(
        s.strip_prefix("Some(")
          .and_then(|s| s.strip_suffix(')'))
          .and_then(|i| i.parse::<u64>().ok())
          .ok_or("Invalid first_bad")?,
      ),
      _ => return Err("Inconsistent first_bad".into()),
    };
    if max < 0.0 || rel < 0.0 || bad > diff {
      return Err(format!("Inconsistent {name} error metrics"));
    }
    row[name] = json!({"diff":diff,"bad":bad,"max":max,"rel_l2":rel,"first_bad":first});
    Ok(())
  }
}

pub(in crate::workflow::history) fn parse(text: &str) -> Query<Report> {
  let mut out = Report::new(&[
    "case",
    "input",
    "before_us",
    "traced_us",
    "after_us",
    "graph_us",
    "write_us",
    "read_us",
    "stable",
    "exact",
    "hidden",
    "projection",
    "nonfinite",
    "use",
  ]);
  let mut mode = None;
  let mut closed = false;
  let mut all_exact = true;
  let mut pass = 0;
  let mut row = json!({});
  for line in text.lines() {
    let Some((key, _)) = line.split_once('=') else {
      continue;
    };
    if !matches!(
      key,
      "mode" | "case" | "checked" | "tensor" | "nonfinite" | "closed"
    ) {
      continue;
    }
    let fields = Fields::parse(line)?;
    let tag = fields.get(key)?;
    if key == "mode" && mode.is_none() {
      mode = Some(tag);
      out.summary = json!({"scope":"local_graph_replay","use":"diagnostic","mode":tag,
        "mask":fields.read::<u32>("mask")?,"next_mask":fields.get("next_mask")?});
      continue;
    }
    if closed || mode.is_none() || (key != "tensor" && mode != Some(tag)) {
      return Err("Inconsistent graph replay mode or completion".into());
    }
    if key == "tensor" && pass == 3 {
      fields.tensor(&mut row)?;
      continue;
    }
    if key == "closed" && pass == 0 && !out.rows.is_empty() {
      if fields.read::<bool>("exact")? != all_exact {
        return Err("Inconsistent graph replay completion".into());
      }
      closed = true;
      continue;
    }
    let n = fields.read::<u64>(if key == "case" { "valid" } else { "rows" })?;
    if n == 0 || (pass != 0 && row["input"] != n) {
      return Err("Inconsistent valid rows in graph replay".into());
    }
    if pass == 0 {
      row = json!({"case":tag,"input":n,"use":"diagnostic"});
    }
    match key {
      "case" if pass < 3 && fields.read::<usize>("pass")? == pass + 1 => {
        row[["before_us", "traced_us", "after_us"][pass]] = json!(fields.read::<u64>("us")?);
        for k in [
          "graphs", "graph_us", "writes", "write_us", "reads", "read_us",
        ] {
          let v = fields.read::<u64>(k)?;
          if pass == 1 {
            row[k] = json!(v);
          } else if v != 0 {
            return Err("Unexpected counters in an untraced graph replay".into());
          }
        }
        pass += 1;
        continue;
      }
      "nonfinite" if pass < 3 => {
        row["nonfinite"] = json!(true);
        all_exact = false;
      }
      "checked" if pass == 3 => {
        let stable = fields.read::<bool>("stable")?;
        let exact = fields.read::<bool>("exact")?;
        let projection = tag.starts_with("projection");
        let features = projection || tag == "joint" || tag.starts_with("borrow");
        if row["hidden"].is_null() != projection
          || row["projection"].is_null() == features
          || exact
            != ["hidden", "projection"]
              .iter()
              .all(|k| row[k].is_null() || row[k]["diff"] == 0)
        {
          return Err("Missing or inconsistent graph tensor checks".into());
        }
        row["stable"] = json!(stable);
        row["exact"] = json!(exact);
        all_exact &= exact && stable;
      }
      _ => return Err("Missing or misplaced graph replay record".into()),
    }
    out.rows.push(row.take());
    pass = 0;
  }
  if !closed {
    return Err("Incomplete graph replay".into());
  }
  out.omit_absent_columns();
  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn keeps_raw_passes_and_distinguishes_tolerance_from_equality() {
    let log = "mode=projectiong2 mask=96 next_mask=None
case=projectiong2 valid=17 pass=1 us=11 graphs=0 graph_us=0 writes=0 write_us=0 reads=0 read_us=0
case=projectiong2 valid=17 pass=2 us=15 graphs=1 graph_us=8 writes=1 write_us=2 reads=1 read_us=3
case=projectiong2 valid=17 pass=3 us=12 graphs=0 graph_us=0 writes=0 write_us=0 reads=0 read_us=0
tensor=projection diff=1 bad=0 max=0.001 rel_l2=0.002 first_bad=None
checked=projectiong2 rows=17 stable=true exact=false
closed=projectiong2 exact=false";
    let report = parse(log).unwrap();
    let row = &report.rows[0];
    assert_eq!(report.summary["scope"], "local_graph_replay");
    assert_eq!(row["use"], "diagnostic");
    assert_eq!(row["input"], 17);
    assert_eq!(row["before_us"], 11);
    assert_eq!(row["traced_us"], 15);
    assert_eq!(row["after_us"], 12);
    assert_eq!(row["graph_us"], 8);
    assert_eq!(row["projection"]["bad"], 0);
    assert_eq!(row["exact"], false);
    assert!(parse(&log.replace("pass=2", "pass=1")).is_err());
    assert!(parse(&log.replace("rows=17", "rows=64")).is_err());
    assert!(parse(log.split("closed=").next().unwrap()).is_err());
  }
}
