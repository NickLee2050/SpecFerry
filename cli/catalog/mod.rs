//! Read-only archive discovery. Directory names identify sources, never measurements.
mod records;
use crate::common::{child, repository, Options, Platform, Query, Report};
use crate::platform::{np101, rk1828, LEDGER};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Args)]
pub struct Experiments {
    #[command(subcommand)]
    action: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Inspect known layouts without opening measurement payloads.
    List,
    /// Show evidence for a listed source, relative to the same location.
    Show { id: String },
    /// Match a source ID or recorded task name.
    Search { term: String },
}

#[derive(Args)]
pub struct Context {}

struct Entry {
    id: String,
    dir: PathBuf,
    kind: &'static str,
}

fn present(dir: &Path, name: &str) -> bool {
    dir.join(name).symlink_metadata().is_ok()
}

fn layout(dir: &Path) -> Option<&'static str> {
    if child(dir, "evidence/tasks.tsv").is_ok() {
        return Some(if child(dir, "evidence/samples.jsonl").is_ok() {
            "samples"
        } else if child(dir, "evidence/summary.tsv").is_ok() {
            "queue"
        } else {
            "events"
        });
    }
    if [
        "result.json",
        "board/result.json",
        "device/measured.0.json",
        "native/measured.0.json",
        "board/native/measured.0.json",
        "native-run/board/native/measured.0.json",
        "measured.0.json",
        "health.json",
        "incident.json",
        "preflight.json",
    ]
    .iter()
    .any(|name| child(dir, name).is_ok())
    {
        return Some("np101");
    }
    None
}

fn scan(root: &Path, opts: &Options) -> Query<Vec<Entry>> {
    let mut entries = vec![];
    if !root.is_dir() {
        return Err("Select an archive or experiment directory".into());
    }
    let checkout = repository(root);
    let mut bases = vec![];
    if checkout {
        for relative in [".cache/rk1828", ".cache/runs"] {
            let path = root.join(relative);
            if path.is_dir() && path.canonicalize().ok().as_ref() == Some(&path) {
                bases.push(path);
            }
        }
    } else {
        bases.push(root.to_owned());
    }
    for base in bases {
        let mut dirs = vec![];
        if layout(&base).is_some() {
            dirs.push(base.clone());
        } else {
            for item in base.read_dir().map_err(|e| e.to_string())? {
                let item = item.map_err(|e| e.to_string())?;
                if item.file_type().map_err(|e| e.to_string())?.is_dir() {
                    dirs.push(item.path());
                }
            }
            for sub in [
                "feature-1414/dispatch",
                "feature-1414/validation",
                "feature-1414/e4b-1920-1221",
            ] {
                let dir = base.join(sub);
                if dir.canonicalize().ok().as_ref() == Some(&dir) {
                    dirs.push(dir);
                }
            }
        }
        for dir in dirs {
            let kind = layout(&dir).unwrap_or("unparsed");
            let platform = match kind {
                "np101" => Some(Platform::Np101),
                "unparsed" if base.ends_with("runs") => Some(Platform::Np101),
                "unparsed" if !base.ends_with("rk1828") => opts.platform,
                _ => Some(Platform::Rk1828),
            };
            if opts.platform.is_some() && opts.platform != platform {
                continue;
            }
            let prefix = match platform {
                Some(Platform::Np101) => "np101",
                Some(Platform::Rk1828) => "rk1828",
                None => "unknown",
            };
            let relative = dir.strip_prefix(root).unwrap();
            let id = format!(
                "{prefix}:{}",
                if relative.as_os_str().is_empty() {
                    ".".into()
                } else {
                    relative.to_string_lossy()
                }
            );
            entries.push(Entry { id, dir, kind });
        }
    }
    entries.sort_by_key(|e| (e.kind == "unparsed", e.id.clone()));
    Ok(entries)
}

fn recovery(root: &Path) -> &'static str {
    let base = if repository(root) {
        root.join(".cache/runs")
    } else {
        root.to_owned()
    };
    if present(&base, np101::MARKER) {
        "required"
    } else {
        "unknown"
    }
}

fn list_row(e: &Entry) -> Value {
    json!({"id":e.id,"layout":e.kind,"source":e.dir,"hold":present(&e.dir,"control/halt")||present(&e.dir,np101::MARKER)})
}

pub fn experiments(location: &Path, opts: &Options, args: &Experiments) -> Query<Report> {
    let mut entries = scan(location, opts)?;
    let mut report = Report::new(match args.action {
        Action::List => &["id", "layout", "hold"],
        _ => &[
            "id", "tag", "state", "index", "repeat", "variant", "input", "output", "ttft_s",
        ],
    });
    let term = match &args.action {
        Action::List => None,
        Action::Show { id } => {
            entries.retain(|e| {
                e.id == *id
                    || e.dir
                        .strip_prefix(location)
                        .is_ok_and(|p| p == Path::new(id))
            });
            if entries.len() != 1 {
                return Err("Use a unique ID from experiments list at this location".into());
            }
            None
        }
        Action::Search { term } => Some(term.to_lowercase()),
    };
    let mut aliases = 0;
    for entry in &entries {
        let matches = term
            .as_ref()
            .is_none_or(|t| entry.id.to_lowercase().contains(t));
        if matches!(&args.action, Action::List) || entry.kind == "unparsed" {
            if matches {
                report.rows.push(list_row(entry));
            }
            continue;
        }
        if entry.kind == "np101" && !matches {
            continue;
        }
        let before = report.rows.len();
        if let Err(e) = records::details(location, entry, &mut report, &mut aliases) {
            report.errors.push(format!("{}: {e}", entry.id));
        }
        if let Some(term) = term.as_ref().filter(|_| !matches) {
            let new_rows = report.rows.split_off(before);
            report.rows.extend(new_rows.into_iter().filter(|row| {
                row["tag"]
                    .as_str()
                    .is_some_and(|tag| tag.to_lowercase().contains(term))
            }));
        }
    }
    let samples = report
        .rows
        .iter()
        .filter(|r| r["line"].is_number() || r["scope"].is_string())
        .count();
    report.summary = json!({"np101_recovery":recovery(location),"aliases_omitted":aliases,"location":location,"measurements":samples});
    Ok(report)
}

pub fn context(location: &Path, opts: &Options, _args: &Context) -> Query<Report> {
    let entries = scan(location, opts)?;
    let mut report = Report::new(&["id", "layout", "hold", "last_event", "state"]);
    let mut scopes = BTreeMap::new();
    let branch = if repository(location) {
        if opts.platform != Some(Platform::Np101) {
            let mut ledger = Report::new(&[]);
            if let Ok(file) = child(location, LEDGER) {
                rk1828::ledger::load(&file, &mut ledger)?;
                report.errors.extend(ledger.errors);
                for row in ledger.rows {
                    *scopes
                        .entry(row["scope"].as_str().unwrap_or("unknown").to_owned())
                        .or_insert(0) += 1;
                }
            }
        }
        child(location, ".git/HEAD")
            .ok()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|s| s.trim().trim_start_matches("ref: refs/heads/").to_owned())
    } else {
        None
    };
    for entry in entries.iter().filter(|e| e.kind != "unparsed") {
        let mut row = list_row(entry);
        if entry.kind == "np101" {
            if present(&entry.dir, "incident.json") {
                row["state"] = json!("incident");
            }
            if location == entry.dir || entries.len() == 1 {
                let mut health = Report::new(&[]);
                if np101::health::status(&entry.dir, &mut health).is_ok() {
                    row["health"] = health.summary;
                    if row["health"]["recovery"] == "required" {
                        row["hold"] = json!(true);
                    }
                    report.errors.extend(health.errors);
                }
            }
        } else {
            let events = records::events(&entry.dir, &mut report)?;
            if let Some(event) = events.get("queue") {
                row["state"] = json!(event.state);
            }
            row["last_event"] = json!(events.values().map(|ev| &ev.time).max());
        }
        report.rows.push(row);
    }
    report.rows.sort_by(|a, b| {
        b["hold"]
            .as_bool()
            .cmp(&a["hold"].as_bool())
            .then_with(|| b["last_event"].as_str().cmp(&a["last_event"].as_str()))
    });
    report.summary = json!({"location":location,"branch":branch,"live":false,"np101_recovery":recovery(location),
        "sources":entries.len(),"unparsed":entries.len()-report.rows.len(),"published_scopes":scopes,
        "next":"specferry experiments show <id> --location <same-location>"});
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_runs() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("tests/fixtures/specferry");
        let opts = Options::default();
        let report = experiments(
            &path,
            &opts,
            &Experiments {
                action: Action::Search {
                    term: "np101:".into(),
                },
            },
        )
        .unwrap();
        assert_eq!(report.rows.len(), 2);
        assert_ne!(report.rows[0]["id"], report.rows[1]["id"]);
    }

    #[test]
    #[cfg(unix)]
    fn alias_is_not_a_second_measurement() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("catalog-alias-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for name in ["original", "linked"] {
            let dir = root.join(name);
            fs::create_dir_all(dir.join("evidence")).unwrap();
            fs::create_dir_all(dir.join("results")).unwrap();
            fs::write(dir.join("evidence/tasks.tsv"), "T\tx\tdone\t0\n").unwrap();
            fs::write(
                dir.join("evidence/summary.tsv"),
                "tag\tstate\nx\treleased\n",
            )
            .unwrap();
        }
        fs::create_dir(root.join("original/results/x")).unwrap();
        std::os::unix::fs::symlink(
            root.join("original/results/x"),
            root.join("linked/results/x"),
        )
        .unwrap();
        let search = |path: &Path| {
            experiments(
                path,
                &Options::default(),
                &Experiments {
                    action: Action::Search { term: "x".into() },
                },
            )
            .unwrap()
        };
        let both = search(&root);
        assert_eq!(both.summary["measurements"], 1);
        assert_eq!(both.summary["aliases_omitted"], 1);
        let isolated = search(&root.join("linked"));
        assert_eq!(isolated.summary["measurements"], 0);
        assert!(!isolated.warnings.is_empty());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn retry_does_not_release_previous_results() {
        let root = std::env::temp_dir().join(format!("catalog-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let run = root.join("job");
        std::fs::create_dir_all(run.join("evidence")).unwrap();
        std::fs::create_dir_all(run.join("results/x")).unwrap();
        for f in ["pass", "status", "released"] {
            std::fs::write(run.join("results/x").join(f), "0").unwrap();
        }
        std::fs::write(
            run.join("evidence/samples.jsonl"),
            "{\"tag\":\"x\",\"variant\":\"wide\"}\n{\"tag\":\"x\",\"variant\":\"tail\"}\n",
        )
        .unwrap();
        let tasks = run.join("evidence/tasks.tsv");
        let event = "T\tx\trunning\t123\nT\tx\tobserved\t2\n";
        let query = || {
            experiments(
                &root,
                &Options::default(),
                &Experiments {
                    action: Action::Show {
                        id: "rk1828:job".into(),
                    },
                },
            )
            .unwrap()
        };
        std::fs::write(&tasks, event).unwrap();
        let rows = query().rows;
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r["released"] == true));
        std::fs::write(&tasks, format!("{event}T\tx\trunning\t123\npartial")).unwrap();
        let retry = query();
        assert!(!retry.warnings.is_empty());
        assert!(retry.rows.iter().all(|r| r["released"] == false));
        std::fs::remove_dir_all(root).unwrap();
    }
}
