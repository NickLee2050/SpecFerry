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
pub struct Help {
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

fn targets() -> Vec<String> {
  crate::workflow::registry::Catalog::load(std::path::Path::new(""))
    .and_then(|db| {
      Ok(
        db.entries("targets")?
          .into_iter()
          .map(|(k, _)| k.to_owned())
          .collect(),
      )
    })
    .unwrap_or_default()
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

impl Help {
  pub fn report(&self, location: Option<&std::path::Path>) -> Query<Report> {
    let root = root();
    let topic = self.topic.join(" ");
    let topic = if topic == "commands" {
      ""
    } else {
      topic.as_str()
    };
    if matches!(topic, "targets" | "topics" | "examples") {
      if self.target.is_some() {
        return Err("--target requires profiles or experiments".into());
      }
      return topic_report(&self.topic, location);
    }
    let catalog_topic = matches!(topic, "profiles" | "experiments");
    let mut report = if catalog_topic {
      Report::new(&["name", "description"])
    } else {
      Report::new(&["name", "access", "description"])
    };
    report.summary = json!({"list":if topic.is_empty(){"commands"}else{&topic}});
    if let Some(target) = &self.target {
      if !matches!(topic, "profiles" | "experiments") {
        return Err("--target requires profiles or experiments".into());
      }
      let targets = targets();
      if !targets.contains(target) {
        return Err(format!("Choose a target from {}", targets.join(", ")));
      }
      if target != "rk1828" {
        return Ok(report);
      }
    }
    let catalog = match topic {
      "profiles" => Some(choices(&root, "bench requests", "profile")),
      "experiments" => Some(choices(&root, "bench parity", "experiment")),
      _ => None,
    };
    if let Some(items) = catalog {
      for name in items {
        let description = match name.as_str() {
          _ if topic == "profiles" => {
            let b = crate::bench::binding(&name)?;
            let description = format!(
              "RK1828 {} {} {}{} {}{}",
              b.model,
              b.precision,
              if b.replay { "M" } else { "C" },
              b.capacity,
              b.description,
              if b.independent { " (independent)" } else { "" }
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
    for name in topic.split_whitespace() {
      node = node
        .find_subcommand(name)
        .filter(|n| !n.is_hide_set())
        .ok_or_else(|| {
          let mut names = node
            .get_subcommands()
            .filter(|s| !s.is_hide_set())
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
      let access = match (topic, name) {
        ("", "bench") | ("bench", _) => "device optional",
        ("", "compile") | ("compile", _) => "local or remote build",
        ("", "manage") | ("manage", "env" | "queues" | "jobs" | "artifacts") => "action dependent",
        ("manage", "workspace" | "models") | ("", "analyze") => "action dependent",
        ("analyze", "ledger") | ("manage", "reports") => "writes",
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
  let targets = targets().join("  ");
  let mut out = format!(
    "SpecFerry {}   Build, run and compare edge inference\n\
 Usage   specferry <command> [options]\nTargets {targets}\n",
    env!("CARGO_PKG_VERSION")
  );
  for (heading, examples) in [
    (
      "Start here",
      &[
        ("help commands", "Browse commands"),
        ("manage env --show", "Local environment"),
        ("manage models", "Inspect catalog"),
        ("manage artifacts --deployed", "Check deployments offline"),
      ][..],
    ),
    (
      "Build and benchmark",
      &[
        (
          "compile program --name cli --target native --dry-run",
          "Preview",
        ),
        (
          "bench parity --name rust-parity --dry-run",
          "Preview jobs and budgets",
        ),
        (
          "bench parity --name rust-parity --background",
          "Run on hardware",
        ),
      ][..],
    ),
    (
      "Inspect a run   Replace <dir> with the printed run path",
      &[
        ("manage queues", "Inspect queues"),
        (
          "manage jobs --all-queues --failed --summary",
          "Failures by queue",
        ),
        ("manage jobs --location <dir>", "Inspect job evidence"),
        (
          "analyze performance --location <dir>",
          "View recorded performance",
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
      let full = format!("  {line:<46}  {description}\n");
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
  out.push_str("\nMore   specferry help bench | specferry --help | man specferry\n");
  out
}
impl Help {
  pub fn text(&self, location: Option<&std::path::Path>) -> Query<String> {
    if self.target.is_some() {
      return render(&self.report(location)?);
    }
    help_text(&self.topic, location)
  }
}
fn render(report: &Report) -> Query<String> {
  let mut buf = vec![];
  report
    .write(&Default::default(), &mut buf)
    .map_err(|e| e.to_string())?;
  String::from_utf8(buf).map_err(|e| e.to_string())
}
fn help_text(topic: &[String], location: Option<&std::path::Path>) -> Query<String> {
  let mut cmd = root();
  let path = topic.join(" ");
  match path.as_str() {
    "" | "examples" => return Ok(homepage()),
    "topics" => {
      return Ok(
        concat!(
          "commands   Workflow commands\n",
          "examples   Common workflows\n",
          "targets    Execution targets\n",
          "profiles   Supervised profiles\n",
          "experiments   Experiment templates\n"
        )
        .into(),
      )
    }
    "targets" | "profiles" | "experiments" => {
      return render(
        &Help {
          topic: topic.to_vec(),
          target: None,
          format: None,
        }
        .report(location)?,
      )
    }
    "commands" => (),
    _ => {
      for name in topic {
        cmd = cmd
          .find_subcommand(name)
          .filter(|n| !n.is_hide_set())
          .ok_or_else(|| format!("Unknown command: {name}"))?
          .clone();
      }
    }
  }
  Ok(format!("{}\n", cmd.render_long_help()))
}

fn topic_report(topic: &[String], location: Option<&std::path::Path>) -> Query<Report> {
  match topic.join(" ").as_str() {
    "targets" => {
      let root = match location {
        Some(p) => crate::common::locate(Some(p))?,
        None => crate::common::locate(None).unwrap_or_default(),
      };
      let db = crate::workflow::registry::Catalog::load(&root)?;
      let mut report = Report::new(&["name", "status", "backends", "description"]);
      for (key, entry) in db.entries("targets")? {
        report
          .rows
          .push(json!({"name":key,"backends":entry["backends"],
          "description":entry["description"],
          "status":entry["status"].as_str().unwrap_or("active")}));
      }
      Ok(report)
    }
    "topics" | "examples" => {
      let mut report = Report::new(&["line"]);
      for line in help_text(topic, location)?.lines() {
        report.rows.push(json!({"line":line}))
      }
      Ok(report)
    }
    _ => Err("Unknown topic".into()),
  }
}
