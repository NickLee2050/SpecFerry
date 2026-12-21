pub mod generation;
pub mod health;

use crate::common::Query;
use serde_json::Value;
use std::path::Path;

pub const MARKER: &str = "np101-recovery-required.json";

pub fn read(path: &Path) -> Query<Value> {
    if !path.is_file() {
        return Err(format!("Expected a JSON file: {}", path.display()));
    }
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let data: Value = serde_json::from_reader(f).map_err(|e| format!("{}: {e}", path.display()))?;
    if !data.is_object() {
        return Err(format!("Expected an object: {}", path.display()));
    }
    Ok(data)
}
