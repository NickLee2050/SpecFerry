use clap::{CommandFactory, Parser};
use specferry::workflow::Manage;
use specferry::{Cli, Command};
use std::process::ExitCode;

fn main() -> ExitCode {
  if std::env::args_os().len() == 1 {
    return specferry::discovery::print_page(specferry::discovery::homepage());
  }
  let mut cli = Cli::parse();
  let page = |result: Result<String, String>| match result {
    Ok(text) => specferry::discovery::print_page(text),
    Err(e) => {
      eprintln!("error: {e}");
      ExitCode::FAILURE
    }
  };
  if let Command::Help(help) = &cli.command {
    if let Some(text) = help.manual() {
      return page(Ok(text));
    }
    if !cli.options.json && !cli.options.compact {
      return page(help.text(cli.options.location.as_deref()));
    }
    cli.options.limit.get_or_insert(std::num::NonZeroUsize::MAX);
  }
  if let Command::Manage(Manage::Env(env)) = &cli.command {
    if env.shell {
      return page(
        specferry::common::locate(cli.options.location.as_deref())
          .and_then(|root| env.exports(&root)),
      );
    }
  }
  if let Command::Analyze(args) = &cli.command {
    if let Err(msg) = args.validate_arguments() {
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
  if matches!(&cli.command, Command::Manage(Manage::Env(e)) if e.exec) && report.errors.is_empty() {
    return ExitCode::SUCCESS;
  }
  let output = std::io::stdout().lock();
  let written = if matches!(&cli.command,Command::Analyze(a) if a.markdown() && !opts.json) {
    report.markdown(opts, output)
  } else {
    report.write(opts, output)
  };
  if let Err(e) = written {
    if e.kind() != std::io::ErrorKind::BrokenPipe {
      eprintln!("error: {e}");
      return ExitCode::FAILURE;
    }
  }
  ExitCode::from(u8::from(!report.errors.is_empty()))
}
