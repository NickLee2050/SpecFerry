pub mod np101;
pub mod rk1828;

use crate::common::{child, repository, Options, Platform, Query};
use std::path::{Path, PathBuf};

pub const LEDGER: &str = "docs/rk1828/performance/generation-coverage.tsv";

pub fn source(location: &Path, opts: &Options, metrics: bool) -> Query<(Platform, PathBuf)> {
    if !repository(location) {
        let rk = location.join("control/jobs").exists()
            || location.join("generation-coverage.tsv").exists()
            || location.extension().is_some_and(|e| e == "tsv")
            || location.file_name().is_some_and(|s| s == "jobs");
        let kind = if rk {
            Platform::Rk1828
        } else {
            Platform::Np101
        };
        if opts.platform.is_some_and(|p| p != kind) {
            return Err("Location does not match --platform".into());
        }
        if rk && !metrics && location.is_file() {
            let dir = location
                .parent()
                .and_then(Path::parent)
                .ok_or("Expected a queue file")?;
            if !(location == dir.join("control/jobs") || location == dir.join("evidence/tasks.tsv"))
            {
                return Err("Expected control/jobs or evidence/tasks.tsv".into());
            }
            return Ok((kind, dir.to_owned()));
        }
        return Ok((kind, location.to_owned()));
    }
    if metrics {
        if opts.platform == Some(Platform::Np101) {
            return Err("Select an NP101 run under .cache/runs with --location".into());
        }
        return Ok((Platform::Rk1828, child(location, LEDGER)?));
    }

    // Only inspect immediate children with a known queue signature.
    let mut candidates = vec![];
    if opts.platform != Some(Platform::Np101) {
        let root = location.join(".cache/rk1828");
        if root.exists() {
            let root = root.canonicalize().map_err(|e| e.to_string())?;
            if !root.starts_with(location) {
                return Err(
                    "Queue directory outside checkout. Select it explicitly with --location".into(),
                );
            }
            for item in root.read_dir().map_err(|e| e.to_string())? {
                let item = item.map_err(|e| e.to_string())?;
                if !item.file_type().map_err(|e| e.to_string())?.is_dir() {
                    continue;
                }
                let dir = item.path();
                if dir.join("control/jobs").is_file() && dir.join("evidence/tasks.tsv").is_file() {
                    candidates.push((Platform::Rk1828, dir));
                }
            }
        }
    }
    let runs = location.join(".cache/runs");
    if opts.platform != Some(Platform::Rk1828) && runs.join(np101::MARKER).is_file() {
        child(location, ".cache/runs/np101-recovery-required.json")?;
        candidates.push((Platform::Np101, runs));
    }
    match candidates.len() {
        0 => Err("No local queue or recovery record. Select a run with --location".into()),
        1 => Ok(candidates.remove(0)),
        _ => {
            let mut names: Vec<_> = candidates
                .iter()
                .map(|(_, p)| p.display().to_string())
                .collect();
            names.sort();
            Err(format!(
                "Select one source with --location: {}",
                names.join(", ")
            ))
        }
    }
}
