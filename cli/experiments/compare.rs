use super::{accept, load, Comparison};
use crate::common::{locate, Query, Report};
use serde_json::{json, Value};
use std::path::Path;

impl Comparison {
  pub fn axis(&self) -> Query<(&'static str, &str, &str)> {
    let mut result = self
      .candidate
      .as_ref()
      .map(|_| ("file", "baseline", "candidate"));
    for (key, filter) in [
      ("backend", &self.filters.backend),
      ("decoder", &self.filters.precision),
    ] {
      if let Some((a, b)) = filter.as_deref().and_then(|f| f.split_once(',')) {
        if result.is_some()
          || b.contains(',')
          || a.is_empty()
          || b.is_empty()
          || a.eq_ignore_ascii_case(b)
          || (key == "decoder" && super::precision(a) == super::precision(b))
        {
          return Err("Choose one comparison dimension and two distinct values".into());
        }
        result = Some((key, a, b));
      }
    }
    result.ok_or("Use --backend A,B, --precision A,B or --location FILE --candidate FILE".into())
  }
}

fn reason(a: &Value, b: &Value, axis: &str) -> Option<String> {
  for row in [a, b] {
    if !matches!(row["scope"].as_str(), Some("single" | "repeated")) {
      return Some(format!("scope={}", row["scope"]));
    }
  }
  for k in [
    "model",
    "request_id",
    "input",
    "capacity",
    "cap",
    "decoder",
    "timing",
    "output",
    "stop",
  ] {
    if k == axis {
      continue;
    }
    if [a, b]
      .iter()
      .any(|row| row[k].is_null() || row[k].as_str().is_some_and(|s| s.trim().is_empty()))
    {
      return Some(format!("missing {k}"));
    }
    if a[k] != b[k] {
      return Some(format!("different {k}"));
    }
  }
  for row in [a, b] {
    if row["backend"] == "mixed" {
      return Some("mixed backend: diagnostic only".into());
    }
    if row["qualified"] != true && row["external_reference"] != true {
      return Some("unverified backend, timing, quality or release".into());
    }
  }
  if a["qualified"] == true && b["qualified"] == true {
    for key in ["policy", "placement", "width", "path"] {
      if a[key].is_null() || b[key].is_null() {
        return Some(format!("missing {key}"));
      }
      if a[key] != b[key] {
        return Some(format!("different {key}"));
      }
    }
  } else if a["source_type"] != "published" || b["source_type"] != "published" {
    return Some("external reference requires reviewed independent measurements".into());
  }
  None
}

fn ratio(a: &Value, b: &Value, k: &str) -> Option<f64> {
  let x = a[k].as_f64()?;
  let y = b[k].as_f64()?;
  (x > 0.0 && y > 0.0 && (x / y).is_finite()).then_some(x / y)
}

fn pair(a: &Value, b: &Value, issue: Option<String>) -> Value {
  let x = if a.is_null() { b } else { a };
  let reference = a["external_reference"] == true || b["external_reference"] == true;
  let mut row = json!({
    "source_type":x["source_type"],
    "base_target": a["target"],
    "new_target": b["target"],
    "use":if issue.is_some() {"excluded"} else if reference {"external-reference"}
      else {"comparison"},
    "model": x["model"],
    "input": x["input"],
    "baseline": a,
    "candidate": b,
    "base_decoder": a["decoder"],
    "new_decoder": b["decoder"],
    "base_n": a["output"],
    "new_n": b["output"],
    "base_backend": a["backend"],
    "new_backend": b["backend"],
    "base_ctx": a["capacity"],
    "new_ctx": b["capacity"],
    "base_ttft": a["ttft_s"],
    "new_ttft": b["ttft_s"],
    "base_decode": a["decode_tok_s"],
    "new_decode": b["decode_tok_s"],
    "reason": issue,
    "ttft_x": null,
    "decode_x": null,
    "output_x": null
  });
  if a.is_null() || b.is_null() || a["target"] == b["target"] {
    row["target"] = x["target"].clone();
  }
  if issue.is_none() {
    row["ttft_x"] = json!(ratio(a, b, "ttft_s"));
    row["decode_x"] = json!(ratio(b, a, "decode_tok_s"));
    row["output_x"] = json!(ratio(b, a, "output_tok_s"));
  }
  row
}

pub fn compare(location: &Path, args: &Comparison) -> Query<Report> {
  let (axis, base, candidate) = args.axis()?;
  let mut data = load(location, &args.filters)?;
  let (left, right): (Vec<_>, Vec<_>) = if let Some(path) = &args.candidate {
    let other = locate(Some(path))?;
    if !location.is_file() || !other.is_file() || location == other {
      return Err("Choose two distinct files".into());
    }
    let other = load(&other, &args.filters)?;
    data.errors.extend(other.errors);
    (data.rows, other.rows)
  } else {
    data
      .rows
      .into_iter()
      .partition(|r| accept(r, axis, Some(base)))
  };
  let mut report = Report::new(&[
    "source_type",
    "base_target",
    "new_target",
    "use",
    "model",
    "input",
    "base_backend",
    "new_backend",
    "base_decoder",
    "new_decoder",
    "base_ctx",
    "new_ctx",
    "base_n",
    "new_n",
    "base_ttft",
    "new_ttft",
    "ttft_x",
    "base_decode",
    "new_decode",
    "decode_x",
    "output_x",
    "reason",
  ]);
  report.errors = data.errors;
  let mut matched = 0;
  let mut used = vec![false; right.len()];
  for a in &left {
    let peers: Vec<_> = right
      .iter()
      .enumerate()
      .filter(|(_, b)| {
        if axis == "file" && left.len() == 1 && right.len() == 1 {
          return true;
        }
        ["model", "input", "decoder", "backend"]
          .iter()
          .all(|&k| k == axis || (axis == "file" && k == "backend") || a[k] == b[k])
      })
      .collect();
    let exact: Vec<_> = peers
      .iter()
      .copied()
      .filter(|(_, b)| reason(a, b, axis).is_none())
      .collect();
    let chosen = match (&exact[..], &peers[..]) {
      ([(i, b)], _) => Some((*i, *b)),
      ([], [(i, b)]) => Some((*i, *b)),
      _ => None,
    };
    if let Some((i, b)) = chosen {
      let mut issue = reason(a, b, axis);
      if issue.is_none()
        && left
          .iter()
          .filter(|other| {
            reason(other, b, axis).is_none()
              && (axis != "decoder" || other["backend"] == a["backend"])
          })
          .count()
          != 1
      {
        issue = Some("ambiguous baseline".into());
      }
      if issue.is_none() {
        matched += 1;
      }
      used[i] = true;
      report.rows.push(pair(a, b, issue));
    } else {
      let why = if peers.is_empty() {
        "no matching candidate"
      } else {
        "ambiguous candidate"
      };
      report.rows.push(pair(a, &Value::Null, Some(why.into())));
    }
  }
  for (i, b) in right.iter().enumerate() {
    if !used[i] {
      report
        .rows
        .push(pair(&Value::Null, b, Some("no unique baseline".into())));
    }
  }
  report.rows.sort_by_key(|row| !row["reason"].is_null());
  report.summary = json!({"axis":axis,"baseline":base,"candidate":candidate,"matched":matched,
    "comparisons":report.rows.iter().filter(|row|row["use"]=="comparison").count(),
    "external_references":report.rows.iter().filter(|row|row["use"]=="external-reference").count(),
    "ttft_x":"baseline / candidate (s)", "decode_x":"candidate / baseline (tok/s)",
    "output_x":"candidate / baseline (tok/s)"});
  Ok(report)
}
