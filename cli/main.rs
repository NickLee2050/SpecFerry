use clap::{CommandFactory, Parser};
use specferry::{Cli, Command};
use std::process::ExitCode;

fn main() -> ExitCode {
  if std::env::args_os().len() == 1 {
    return specferry::discovery::print_page(specferry::discovery::homepage());
  }
  let mut cli = Cli::parse();
  if let Command::Env(args) = &cli.command {
    if args.shell {
      let root = specferry::common::locate(cli.options.location.as_deref());
      return match root.and_then(|root| args.exports(&root)) {
        Ok(exports) => specferry::discovery::print_page(exports),
        Err(e) => {
          eprintln!("error: {e}");
          ExitCode::FAILURE
        }
      };
    }
  }
  if let Command::List(args) = &cli.command {
    // Compact discovery must not hide commands beyond the default ten-row query limit.
    cli.options.limit.get_or_insert(std::num::NonZeroUsize::MAX);
    if let Some(text) = args.manual() {
      return specferry::discovery::print_page(text);
    }
  }
  if let Command::Compare(args) = &cli.command {
    if let Err(msg) = args.axis() {
      Cli::command()
        .error(clap::error::ErrorKind::InvalidValue, msg)
        .exit();
    }
  }
  let report = match cli.query() {
    Ok(r) => r,
    Err(e) => {
      eprintln!("error: {e}");
      return ExitCode::FAILURE;
    }
  };
  for msg in &report.warnings {
    eprintln!("warning: {msg}");
  }
  for msg in &report.errors {
    eprintln!("error: {msg}");
  }
  let opts = &cli.options;
  let brief = !opts.json && !opts.verbose && !opts.compact && opts.limit.is_none();
  if brief && report.errors.is_empty() {
    let target = report.summary["target"].as_str().unwrap_or_default();
    let completed = report.summary["preview"] == false;
    match &cli.command {
      Command::Exec(_) => return ExitCode::SUCCESS,
      Command::Build(_) if completed => {
        return specferry::discovery::print_page(format!("Built {target}.\n"));
      }
      Command::Test(_) if completed => {
        return specferry::discovery::print_page(format!("Tests passed for {target}.\n"));
      }
      _ => {}
    }
  }
  if let Err(e) = report.write(&cli.options, std::io::stdout().lock()) {
    if e.kind() != std::io::ErrorKind::BrokenPipe {
      eprintln!("error: {e}");
      return ExitCode::FAILURE;
    }
  }
  ExitCode::from(u8::from(!report.errors.is_empty()))
}
