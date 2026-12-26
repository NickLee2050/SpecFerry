//! Static discovery must work outside a checkout, even without a configured SDK.
mod manual;
use crate::{
  common::{Query, Report},
  Cli,
};
use clap::{Args, Command, CommandFactory, ValueEnum};
use serde_json::json;
use std::io::{self, Write};
use std::process::ExitCode;

#[derive(Args)]
pub struct List {
  /// Command path, targets, profiles or experiments. Omit for top-level commands.
  #[arg(conflicts_with = "format")]
  topic: Vec<String>,
  /// Filter profiles or experiments by execution target.
  #[arg(long, conflicts_with = "format")]
  target: Option<String>,
  /// Emit the full reference to standard output.
  #[arg(long, value_enum, conflicts_with_all = ["json", "compact", "verbose", "limit"])]
  format: Option<Format>,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
  Markdown,
  Man,
}

fn root() -> Command {
  let mut command = Cli::command().disable_help_subcommand(true);
  command.build();
  command
}

fn choices(root: &Command, path: &str, id: &str) -> Vec<String> {
  path
    .split_whitespace()
    .try_fold(root, |cmd, name| cmd.find_subcommand(name))
    .and_then(|cmd| cmd.get_arguments().find(|arg| arg.get_id() == id))
    .map(|arg| {
      arg
        .get_possible_values()
        .iter()
        .filter(|v| !v.is_hide_set())
        .map(|v| v.get_name().to_owned())
        .collect()
    })
    .unwrap_or_default()
}

impl List {
  pub fn report(&self) -> Query<Report> {
    let root = root();
    let topic = self.topic.join(" ");
    let catalog_topic = matches!(topic.as_str(), "targets" | "profiles" | "experiments");
    let mut report = if catalog_topic {
      Report::new(&["name", "description"])
    } else {
      Report::new(&["name", "access", "description"])
    };
    report.summary = json!({"list":if topic.is_empty(){"commands"}else{&topic}});
    if let Some(target) = &self.target {
      if !matches!(topic.as_str(), "profiles" | "experiments") {
        return Err("--target requires profiles or experiments".into());
      }
      let targets = choices(&root, "doctor", "target");
      if !targets.contains(target) {
        return Err(format!("Choose a target from {}", targets.join(", ")));
      }
      if target != "rk1828" {
        return Ok(report);
      }
    }
    let catalog = match topic.as_str() {
      "targets" => Some(choices(&root, "doctor", "target")),
      "profiles" => Some(choices(&root, "bench schedule", "profile")),
      "experiments" => Some(choices(&root, "bench run", "experiment")),
      _ => None,
    };
    if let Some(items) = catalog {
      for name in items {
        let description = match name.as_str() {
          "host" => "Local development and offline tests",
          "rk1828" => "ARM64 board with PCIe NPU cards",
          "np101-ep" => "Linux x86_64 PCIe endpoint",
          "np101-soc" => "RISC-V board with cross-compiled runtime",
          _ if topic == "profiles" => {
            let b = crate::bench::binding(&name)?;
            let description = format!(
              "RK1828 {} {} C{} {}",
              b.model, b.precision, b.capacity, b.description
            );
            report
              .rows
              .push(json!({"name":name,"description":description}));
            continue;
          }
          "rust-parity" => "RK1828 C++ and Rust generation and Session comparison",
          _ => "See --help",
        };
        report
          .rows
          .push(json!({"name":name,"description":description}));
      }
      return Ok(report);
    }
    let mut node = &root;
    for name in &self.topic {
      node = node.find_subcommand(name).ok_or_else(|| {
        let mut names = node
          .get_subcommands()
          .map(Command::get_name)
          .collect::<Vec<_>>();
        if node.get_name() == "specferry" {
          names.extend(["targets", "profiles", "experiments"])
        }
        format!("Unknown topic {name}. Choose from {}", names.join(", "))
      })?;
    }
    for cmd in node.get_subcommands().filter(|c| !c.is_hide_set()) {
      let name = cmd.get_name();
      let access = match (topic.as_str(), name) {
        ("", "bench") | ("bench", "schedule" | "run") => "device optional",
        ("", "remote") | ("remote", _) => "remote",
        ("", "exec") => "user command",
        ("", "deploy" | "build" | "test")
        | ("bench", "merge" | "trim" | "reorder")
        | ("deploy", "stage" | "gemma") => "writes",
        _ => "local read",
      };
      report.rows.push(json!({"name":name,"access":access,
        "description":cmd.get_about().map(ToString::to_string)}));
    }
    if report.rows.is_empty() {
      return Err(format!("Use specferry {topic} --help for options"));
    }
    Ok(report)
  }
}

pub fn print_page(page: String) -> ExitCode {
  match io::stdout().lock().write_all(page.as_bytes()) {
    Ok(()) => ExitCode::SUCCESS,
    Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
    Err(e) => {
      eprintln!("error: {e}");
      ExitCode::FAILURE
    }
  }
}

pub fn homepage() -> String {
  let mut size = libc::winsize {
    ws_row: 0,
    ws_col: 0,
    ws_xpixel: 0,
    ws_ypixel: 0,
  };
  // TIOCGWINSZ writes exactly one winsize. Pipes get the standard 80-column layout.
  let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut size) } == 0;
  page(if ok && size.ws_col != 0 {
    usize::from(size.ws_col)
  } else {
    80
  })
}

fn page(width: usize) -> String {
  let command = root();
  let targets = choices(&command, "doctor", "target").join("  ");
  let mut out = format!(
    "SpecFerry {}   Build, run and compare edge inference\n\
 Usage   specferry <command> [options]\nTargets {targets}\n",
    env!("CARGO_PKG_VERSION")
  );
  for (heading, examples) in [
    (
      "Start here",
      &[
        ("list --compact", "Browse commands"),
        ("doctor rk1828", "Check local dependencies"),
        ("list profiles --target rk1828", "Find supported workloads"),
        ("list experiments", "Browse experiment templates"),
      ][..],
    ),
    (
      "Build and benchmark",
      &[
        ("build rk1828 --backend all", "Build both implementations"),
        (
          "bench run rust-parity --dry-run",
          "Preview jobs and budgets",
        ),
        (
          "bench run rust-parity --background",
          "Run on hardware, print run path",
        ),
      ][..],
    ),
    (
      "Inspect a run   Replace <dir> with the printed run path",
      &[
        ("status --location <dir>", "Check progress and holds"),
        ("logs --location <dir>", "Inspect recent output"),
        (
          "bench report --location <dir>",
          "Compare results and release",
        ),
      ][..],
    ),
  ] {
    let mut rows = String::new();
    for (args, description) in examples {
      let line = format!("specferry {args}");
      if command
        .clone()
        .try_get_matches_from(line.split_whitespace())
        .is_err()
      {
        continue;
      }
      let full = format!("  {line:<46}{description}\n");
      if full.len() <= width + 1 {
        rows.push_str(&full)
      } else if args.ends_with("--background") {
        rows.push_str(&format!("  {line}\n    Runs on hardware\n"))
      } else {
        rows.push_str(&format!("  {line}\n"))
      }
    }
    if !rows.is_empty() {
      out.push_str(&format!("\n{heading}\n{rows}"))
    }
  }
  out.push_str("\nMore   specferry list bench | specferry --help | man specferry\n");
  out
}
