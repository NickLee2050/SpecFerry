//! Model-independent contracts shared by board runners and replay tools.

pub mod generation;
pub mod kv;
pub mod package;
pub mod prefill;
pub mod requests;
pub mod tensor;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Keep usage, OS-native paths and failure status consistent across device tools.
pub fn main_entry(
    usage: &str,
    run: impl FnOnce(&[std::ffi::OsString]) -> Result<()>,
) -> std::process::ExitCode {
    use std::process::ExitCode;

    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    if arguments.len() == 1 && arguments[0] == "--help" {
        println!("{usage}");
        return ExitCode::SUCCESS;
    }
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
