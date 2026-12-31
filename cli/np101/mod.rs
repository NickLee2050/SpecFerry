//! NP101 execution commands, policy adapters and deployment transport.
mod check;
pub mod ep;
mod host;
mod soc;
mod transport;
mod watchdog;

use clap::Subcommand;
use serde_json::Value;
use specferry_inference::Result;
use std::path::Path;

#[derive(Debug, Clone, Subcommand)]
pub enum Action {
  /// Run one bounded, explicitly selected NP101 EP probe.
  Check(check::Check),
  /// Validate a prepared Qwen generation request and run it with the EP supervisor.
  Ep(crate::deploy::np101::ep::Run),
  /// Stage or reverify an NP101 SoC deployment without running a model.
  Deploy(soc::Deploy),
  /// Submit one bounded NP101 SoC execution and collect its evidence.
  Run(soc::Run),
  /// Resume collection for an existing run without submitting a child.
  Collect(soc::Collect),
  /// Inspect the pinned SoC watchdog or attempt one authorized reset.
  Watchdog(watchdog::Watchdog),
}

impl Action {
  pub fn run(&self, root: &Path) -> Result<Value> {
    let result = match self {
      Self::Check(options) => options.run(root),
      Self::Ep(options) => options.run(root),
      Self::Deploy(options) => options.run(root),
      Self::Run(options) => options.run(root),
      Self::Collect(options) => options.run(root),
      Self::Watchdog(options) => options.run(root),
    }?;
    if result["passed"] == false {
      let output = result["output"]
        .as_str()
        .ok_or("missing NP101 evidence path")?;
      return Err(format!("NP101 execution or acceptance failed, see {output}").into());
    }
    Ok(result)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use clap::Parser;

  #[derive(Parser)]
  struct Command {
    #[command(subcommand)]
    action: Action,
  }

  #[test]
  fn ep_requires_a_graph_package_and_rejects_retired_commands() {
    let ep = [
      "np101",
      "ep",
      "--deployment",
      "w",
      "--request",
      "r",
      "--output",
      "out",
    ];
    assert!(Command::try_parse_from(ep).is_err());
    let ep = ep
      .into_iter()
      .chain(["--package", "model", "--prepare-only"]);
    assert!(Command::try_parse_from(ep.clone()).is_ok());
    assert!(Command::try_parse_from(ep.chain(["--family", "opt"])).is_err());
    for args in [
      &["opt", "--fixture", "f"][..],
      &["compiled-model", "--deployment", "w", "--request", "r"],
    ] {
      let check = ["np101", "check", "--output", "out"];
      assert!(Command::try_parse_from(check.into_iter().chain(args.iter().copied())).is_err());
    }
  }

  #[test]
  fn probe_preview_is_side_effect_free_and_rejects_unsafe_dimensions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let out = root.join("preview");
    let preview = |args: &[&str]| -> Result<Value> {
      let mut cmd = vec![
        "np101",
        "check",
        "--prepare-only",
        "--output",
        out.to_str().unwrap(),
      ];
      cmd.extend_from_slice(args);
      Command::try_parse_from(cmd)?.action.run(root)
    };
    let check = preview(&["lookup", "--operator", "gather"])?;
    assert_eq!(check["arguments"][1], "gather");
    assert_eq!(check["executed"], false);
    assert_eq!(preview(&["cache-append"])?["arguments"][1], "2");
    assert!(preview(&["cache-append", "--rank", "3"]).is_err());
    assert!(preview(&["sampling", "--classes", "9"]).is_err());
    assert!(preview(&["sampling", "--samples", "8193"]).is_err());
    assert!(preview(&["memory", "--timeout", "301"]).is_err());
    assert!(std::fs::read_dir(root)?.next().is_none());
    Ok(())
  }
}
