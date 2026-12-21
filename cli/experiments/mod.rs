mod compare;
use crate::common::{Options, Platform, Query, Report};
use crate::platform::{np101, rk1828, source};
use clap::Args;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Args, Debug)]
pub struct Filters {
    #[arg(long)]
    model: Option<String>,
    /// Backend name, or baseline,candidate in compare.
    #[arg(long)]
    backend: Option<String>,
    /// Decoder precision such as w6, or baseline,candidate in compare.
    #[arg(long)]
    precision: Option<String>,
    /// Exact input token count.
    #[arg(long)]
    input: Option<u64>,
}

#[derive(Args, Debug)]
pub struct Comparison {
    #[command(flatten)]
    pub filters: Filters,
    /// Compare --location against this second explicit data file.
    #[arg(long, requires = "location")]
    pub candidate: Option<PathBuf>,
}

fn precision(value: &str) -> String {
    let lower = value.to_ascii_lowercase();
    match lower.as_str() {
        "w4" | "w6" | "w8" => lower + "a16",
        _ => lower,
    }
}

fn accept(row: &Value, key: &str, filter: Option<&str>) -> bool {
    filter.is_none_or(|value| {
        row[key].as_str().is_some_and(|s| {
            value.split(',').any(|v| {
                if key == "decoder" {
                    precision(s) == precision(v)
                } else {
                    s.eq_ignore_ascii_case(v)
                }
            })
        })
    })
}

fn load(location: &Path, opts: &Options, f: &Filters) -> Query<Report> {
    let (kind, path) = source(location, opts, true)?;
    let mut report = Report::new(&[
        "model",
        "backend",
        "decoder",
        "input",
        "capacity",
        "cap",
        "output",
        "ttft_s",
        "decode_tok_s",
        "output_tok_s",
        "scope",
        "source",
    ]);
    match kind {
        Platform::Rk1828 => rk1828::ledger::load(&path, &mut report)?,
        Platform::Np101 => np101::generation::load(&path, &mut report)?,
    }
    report.rows.retain(|r| {
        accept(r, "model", f.model.as_deref())
            && accept(r, "backend", f.backend.as_deref())
            && accept(r, "decoder", f.precision.as_deref())
            && f.input.is_none_or(|n| r["input"] == n)
    });
    report.rows.sort_by(|a, b| {
        let key = |r: &Value| {
            (
                r["model"].to_string(),
                r["input"].as_u64(),
                r["decoder"].to_string(),
                r["backend"].to_string(),
            )
        };
        key(a).cmp(&key(b))
    });
    Ok(report)
}

pub fn results(location: &Path, opts: &Options, filters: &Filters) -> Query<Report> {
    let mut report = load(location, opts, filters)?;
    let mut scopes = std::collections::BTreeMap::new();
    for row in &report.rows {
        *scopes
            .entry(row["scope"].as_str().unwrap_or("unknown"))
            .or_insert(0) += 1;
    }
    report.summary = json!({"scopes":scopes});
    Ok(report)
}

pub use compare::compare;

#[derive(Args)]
pub struct Coverage {
    #[command(flatten)]
    filters: Filters,
    /// Split counts by the selected execution path.
    #[arg(long)]
    features: bool,
}

pub fn coverage(location: &Path, opts: &Options, args: &Coverage) -> Query<Report> {
    let data = results(location, opts, &args.filters)?;
    let mut report = Report::new(&[
        "model",
        "backend",
        "decoder",
        "path",
        "executed",
        "diagnostic",
        "excluded",
        "summary",
        "other",
        "inputs",
    ]);
    let mut groups = std::collections::BTreeMap::new();
    for row in &data.rows {
        let path = if args.features {
            &row["path"]
        } else {
            &Value::Null
        };
        let key = ["model", "backend", "decoder"].map(|k| row[k].as_str());
        let group=groups.entry((key,path.as_str())).or_insert_with(||json!({
            "model":row["model"],"backend":row["backend"],"decoder":row["decoder"],"path":path,
            "executed":0,"diagnostic":0,"excluded":0,"summary":0,"other":0,"inputs":[], "records":[]
        }));
        let scope = row["scope"].as_str().unwrap_or("unknown");
        let field = match scope {
            "single" | "repeated" | "diagnostic" => "executed",
            "excluded-capacity" => "excluded",
            "summary" => "summary",
            _ => "other",
        };
        group[field] = json!(group[field].as_u64().unwrap() + 1);
        if scope == "diagnostic" {
            group["diagnostic"] = json!(group["diagnostic"].as_u64().unwrap() + 1);
        }
        if field == "executed" {
            if let Some(input) = row["input"].as_u64() {
                group["inputs"].as_array_mut().unwrap().push(json!(input));
            }
        }
        group["records"].as_array_mut().unwrap().push(json!({
            "source":row["source"],"input":row["input"],"capacity":row["capacity"],
            "cap":row["cap"],"output":row["output"],"path":row["path"],"scope":scope
        }));
    }
    report.rows = groups.into_values().collect();
    report.summary = data.summary;
    report.summary["records"] = json!(data.rows.len());
    report.summary["executed"] = json!(report
        .rows
        .iter()
        .filter_map(|r| r["executed"].as_u64())
        .sum::<u64>());
    report.errors = data.errors;
    report.warnings = data.warnings;
    Ok(report)
}
