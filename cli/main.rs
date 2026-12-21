use clap::{CommandFactory, Parser};
use specferry::{Cli, Command};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = Cli::parse();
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
    if let Err(e) = report.write(&cli.options, std::io::stdout().lock()) {
        if e.kind() != std::io::ErrorKind::BrokenPipe {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::from(u8::from(!report.errors.is_empty()))
}
