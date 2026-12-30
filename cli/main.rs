use clap::{CommandFactory, Parser};
use specferry::common::{Options, Report};
use specferry::workflow::Manage;
use specferry::{Cli, Command};
use std::process::ExitCode;

fn failure(message: String, code: u8, json: bool) -> ExitCode {
  eprintln!("error: {message}");
  if json {
    let mut report = Report::new(&[]);
    report.summary = serde_json::json!({"exit_code":code});
    report.errors.push(message);
    let opts = Options {
      json: true,
      ..Default::default()
    };
    if let Err(e) = report.write(&opts, std::io::stdout().lock()) {
      if e.kind() != std::io::ErrorKind::BrokenPipe {
        eprintln!("error: {e}");
      }
    }
  }
  ExitCode::from(code)
}

fn main() -> ExitCode {
  if std::env::args_os().len() == 1 {
    return specferry::discovery::print_page(specferry::discovery::homepage());
  }
  let mut cli = match Cli::try_parse() {
    Ok(cli) => cli,
    Err(e) => {
      // A flag after -- belongs to the delegated program.
      let json = std::env::args_os()
        .skip(1)
        .take_while(|s| s != "--")
        .any(|s| s == "--json");
      if !json || !e.use_stderr() {
        e.exit();
      }
      return failure(e.to_string(), 2, true);
    }
  };
  let page = |result: Result<String, String>| match result {
    Ok(text) => specferry::discovery::print_page(text),
    Err(e) => failure(e, 1, cli.options.json),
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
      if cli.options.json {
        return failure(msg, 2, true);
      }
      Cli::command()
        .error(clap::error::ErrorKind::InvalidValue, msg)
        .exit();
    }
  }
  let report = match cli.query() {
    Ok(r) => r,
    Err(e) => return failure(e, 1, cli.options.json),
  };
  for msg in &report.warnings {
    eprintln!("warning: {msg}");
  }
  for msg in &report.errors {
    eprintln!("error: {msg}");
  }
  let opts = &cli.options;
  if matches!(cli.command, Command::RkGuard(_)) && !opts.json {
    // Controllers compare the complete stdout line, including the ordered owner PIDs.
    if !report.errors.is_empty() {
      return ExitCode::from(3);
    }
    return match report.summary["decision"].as_str() {
      Some(decision) => page(Ok(format!("{decision}\n"))),
      None => ExitCode::FAILURE,
    };
  }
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
