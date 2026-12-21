use super::Query;
use std::path::{Path, PathBuf};

pub fn repository(path: &Path) -> bool {
    path.join("CMakeLists.txt").is_file() && path.join("tools/benchmark").is_dir()
}

pub fn locate(explicit: Option<&Path>) -> Query<PathBuf> {
    if let Some(path) = explicit {
        return path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()));
    }
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    cwd.ancestors()
        .find(|p| repository(p))
        .map(Path::to_owned)
        .ok_or_else(|| "Outside a SpecFerry checkout. Specify --location.".into())
}

// Paths derived from records must stay inside the selected evidence directory.
pub fn child(base: &Path, name: &str) -> Query<PathBuf> {
    let path = base.join(name);
    let resolved = locate(Some(&path))?;
    if !resolved.starts_with(base) || !resolved.is_file() {
        return Err(format!(
            "Not a regular file within the selected location: {}",
            path.display()
        ));
    }
    Ok(resolved)
}
