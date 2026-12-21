//! Reading graph assets and text metadata shared by RK1828 package adapters.
use super::Result;
use crate::graph::Graph;
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

/// PCIe addresses in the order used by four-card text package manifests.
pub const FOUR_CARD_ORDER: [&str; 4] = [
    "0000:01:00.0",
    "0001:11:00.0",
    "0002:21:00.0",
    "0003:31:00.0",
];

pub fn asset(root: &Path, name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    if name.is_empty()
        || !path
            .components()
            .all(|item| matches!(item, Component::Normal(_)))
    {
        return Err(format!("Expected a package-relative asset path, got {name:?}").into());
    }
    Ok(root.join(path))
}

pub fn open(
    root: &Path,
    file: &str,
    card: &str,
    inputs: u32,
    outputs: u32,
    core: u32,
) -> Result<Graph> {
    open_with_capacity(root, file, card, inputs, outputs, core, 0)
}

pub fn open_with_capacity(
    root: &Path,
    file: &str,
    card: &str,
    inputs: u32,
    outputs: u32,
    core: u32,
    output_capacity: usize,
) -> Result<Graph> {
    let directory = asset(root, file)?;
    Graph::open_with_output_capacity(
        OsStr::new(card),
        &directory,
        inputs,
        outputs,
        core,
        output_capacity,
    )
    .map_err(|error| format!("{card} core {core} {}: {error}", directory.display()).into())
}

pub fn numbers<T: FromStr>(input: &str) -> Result<Vec<T>> {
    input
        .split_ascii_whitespace()
        .map(|word| {
            word.parse()
                .map_err(|_| format!("Invalid number {word:?}").into())
        })
        .collect()
}

/// Read one independent prompt per line. Validate the checkpoint-specific
/// vocabulary and capacity before loading graphs, outside request timing.
pub fn requests(path: &Path) -> Result<Vec<Vec<u32>>> {
    request_lines(&fs::read_to_string(path)?)
}

fn request_lines(input: &str) -> Result<Vec<Vec<u32>>> {
    let mut prompts = Vec::new();
    for (line, text) in input.lines().enumerate() {
        let ids = numbers(text)?;
        if ids.is_empty() {
            return Err(format!("Empty request on line {}", line + 1).into());
        }
        prompts.push(ids);
    }
    if prompts.is_empty() {
        return Err("Missing request IDs".into());
    }
    Ok(prompts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_files_preserve_independent_prompts() {
        assert_eq!(
            request_lines("1 2\r\n3\t4\n").unwrap(),
            vec![vec![1, 2], vec![3, 4]]
        );
        for invalid in ["", "1 2\n  \n3", "1\n-3", "1\n4294967296"] {
            assert!(request_lines(invalid).is_err());
        }
    }

    #[test]
    fn rejects_parent_and_absolute_assets() {
        let root = Path::new("weights");
        for bad in ["", ".", "../model", "x/../../model", "/tmp/graph"] {
            assert!(asset(root, bad).is_err());
        }
        assert_eq!(
            asset(root, "layer-05/pre").unwrap(),
            root.join("layer-05/pre")
        );
    }
}
