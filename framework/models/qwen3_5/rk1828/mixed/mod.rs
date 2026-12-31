//! Inspect precisely one W6A16 C128 Prefill. A frozen replay reuses all 48
//! source states, never reporting the repeated continuations as generation.
mod deployment;
mod graphs;
mod plan;
mod runtime;

use super::{Measurement, GIB, STOPS, VOCABULARY, WIDTH};
use crate::graph::TransferOrder;
use crate::runtime::{package, Result};
use plan::*;
use std::ffi::{OsStr, OsString};
use std::path::Path;

pub const USAGE: &str = "Usage: specferry_rk1828_qwen_mixed
  --plan PROMPT_IDS MAX_NEW [OPTIONS]
  --check PACKAGE RECORDS
  --diagnostic DEVICE PACKAGE RECORDS PROMPT_IDS MAX_NEW REFERENCE_IDS OUTPUT_DIR [OPTIONS]
  --diagnostic-frozen DEVICE PACKAGE RECORDS PROMPT_IDS MAX_NEW REFERENCE_IDS OUTPUT_DIR [OPTIONS]

Options: --capacity 128, --stop-id ID (repeatable, replaces default 248046 and 248044)
         --mode serial|row|head|both|group|tensor (single diagnostic only)

Plan and check are offline. Each ID file must contain one line of integer IDs.
Device modes require a separately supervised, permitted run with verified SDK
identity and W6A16 deployment. They inspect exactly one mixed Prefill. Single-run
wall time includes inspection. Decode loop time includes lookup and excludes
handoff and copy checks. Frozen replay compares all six continuation modes and
the 48 state ports against the same Prefill, without reporting generation rates.
The wide-Prefill hold remains in effect until the repeatability issue is resolved.
";

struct Diagnostic<'a> {
  device: &'a OsStr,
  root: &'a Path,
  records: &'a Path,
  output: &'a Path,
  expected: Vec<u32>,
  request: Request,
  frozen: bool,
  mode: Mode,
}

fn ids(path: &OsStr) -> Result<Vec<u32>> {
  let mut rows = package::requests(Path::new(path))?;
  if rows.len() != 1 || rows[0].len() > CAP || rows[0].iter().any(|&id| id as usize >= VOCABULARY) {
    return Err("Expected one valid C128 token sequence per file".into());
  }
  Ok(rows.pop().unwrap())
}

fn number(value: &OsStr) -> Result<u32> {
  let s = value
    .to_str()
    .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
    .ok_or("Expected an unsigned integer")?;
  Ok(s.parse()?)
}

fn options(args: &[OsString], single: bool) -> Result<(Request, Mode)> {
  let [prompt, maximum, flags @ ..] = args else {
    return Err(USAGE.into());
  };
  let mut request = Request {
    prompt: ids(prompt)?,
    maximum: number(maximum)? as usize,
    stops: Vec::new(),
  };
  let mut mode = None;
  let mut capacity = None;
  let mut flags = flags.chunks_exact(2);
  for pair in &mut flags {
    match pair[0].to_str() {
      Some("--capacity") if capacity.is_none() => capacity = Some(number(&pair[1])?),
      Some("--mode") if single && mode.is_none() => {
        mode = Some(
          *MODES
            .iter()
            .find(|item| pair[1] == item.name)
            .ok_or("Unknown mixed Decode mode")?,
        );
      }
      Some("--stop-id") => {
        let id = number(&pair[1])?;
        if request.stops.contains(&id) {
          return Err("Duplicate stop ID".into());
        }
        request.stops.push(id);
      }
      _ => return Err(format!("Unsupported or repeated option {:?}", pair[0]).into()),
    }
  }
  if !flags.remainder().is_empty() {
    return Err("Expected an option and a value".into());
  }
  if capacity.is_some_and(|n| n as usize != CAP) {
    return Err("The mixed W6A16 graph package requires C128".into());
  }
  if request.stops.is_empty() {
    request.stops.extend(STOPS.into_iter().rev());
  }
  request.budget()?;
  Ok((request, mode.unwrap_or(MODES[0])))
}

pub fn run(args: &[OsString]) -> Result<()> {
  match args.first().and_then(|s| s.to_str()) {
    Some("--plan") => {
      let (request, _) = options(&args[1..], false)?;
      let input = request.prompt.len();
      let limit = request.budget()?.limit;
      let padding = CAP - input;
      println!("context={CAP} input={input} padding={padding} maximum={limit} states={STATES}");
      Ok(())
    }
    Some("--check") if args.len() == 3 => {
      deployment::verify(Path::new(&args[1]), Path::new(&args[2]))?;
      println!("Mixed C128 package metadata and memory budgets match");
      Ok(())
    }
    Some("--diagnostic" | "--diagnostic-frozen") if args.len() >= 8 => {
      let frozen = args[0] == "--diagnostic-frozen";
      let mut arguments = args[4..6].to_vec();
      arguments.extend_from_slice(&args[8..]);
      let (request, mode) = options(&arguments, !frozen)?;
      runtime::diagnose(Diagnostic {
        device: &args[1],
        root: Path::new(&args[2]),
        records: Path::new(&args[3]),
        output: Path::new(&args[7]),
        expected: ids(&args[6])?,
        request,
        frozen,
        mode,
      })
    }
    _ => Err(USAGE.into()),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn limits_stop_ids_and_user_overrides() {
    let mut request = Request {
      prompt: vec![],
      maximum: 16,
      stops: vec![248046, 248044],
    };
    assert!(request.budget().is_err());
    request.prompt = vec![12; 96];
    let budget = request.budget().unwrap();
    assert_eq!(budget.limit, 16);
    assert_eq!(budget.stop_reason(248046, 16).unwrap().label(), "eos");
    assert_eq!(budget.stop_reason(248044, 1).unwrap().label(), "eos");
    assert_eq!(budget.stop_reason(7, 16).unwrap().label(), "max_new_tokens");
    assert_eq!(budget.stop_reason(7, 15), None);
    request.maximum = 512;
    let budget = request.budget().unwrap();
    assert_eq!(budget.limit, 33);
    assert_eq!(budget.stop_reason(7, 33).unwrap().label(), "capacity");
    request.prompt.resize(128, 12);
    assert_eq!(request.budget().unwrap().limit, 1);
    request.maximum = 0;
    assert!(request.budget().is_err());
    request.maximum = 1;
    request.prompt[3] = u32::MAX;
    assert!(request.budget().is_err());
    request.prompt[3] = 1;
    request.stops = vec![VOCABULARY as u32];
    assert!(request.budget().is_err());

    let path = std::env::temp_dir().join(format!("specferry-mixed-{}.ids", std::process::id()));
    crate::runtime::tensor::save_results(&path, b"1 2\n").unwrap();
    let check = |flags: &str, single| {
      let mut args = vec![path.clone().into_os_string(), "16".into()];
      args.extend(flags.split_ascii_whitespace().map(OsString::from));
      options(&args, single)
    };
    assert!(check("--capacity 512", false).is_err());
    assert!(check("--stop-id 7 --stop-id 7", true).is_err());
    assert!(check("--mode row", false).is_err());
    for mode in MODES {
      let (request, selected) = check(&format!("--stop-id 7 --mode {}", mode.name), true).unwrap();
      assert_eq!(request.stops, [7]);
      assert_eq!(selected.name, mode.name);
    }
    std::fs::remove_file(path).unwrap();
  }

  #[test]
  fn mixed_widths_and_selector_boundaries() {
    let mut widths = [0; 3];
    for index in 0..24 {
      if index % 4 == 3 {
        assert!(layer_rows(index).is_err());
      } else {
        let width = layer_rows(index).unwrap();
        widths[[16, 64, 128].iter().position(|&n| n == width).unwrap()] += 1;
      }
    }
    assert_eq!(widths, [1, 5, 12]);
    assert_eq!(layer_rows(8).unwrap(), 16);
    assert_eq!(selector_index(32, 0, 11).unwrap(), 32 * 1024 + 3);
    assert_eq!(
      selector_index(0, 127, VOCABULARY - 1).unwrap(),
      128 * 1024 - 1
    );
    assert!(selector_index(32, 96, 0).is_err());
  }

  #[test]
  fn left_padding_preserves_positions_masks_and_valid_kv_slots() {
    let mut wide = Positions::new(128).unwrap();
    let mut step = Positions::new(1).unwrap();
    assert!(Positions::new(64).is_err());
    assert!(wide.prepare(1, 0).is_err());
    assert!(wide.prepare(0, 128).is_err());
    assert!(step.prepare(128, 0).is_err());
    for padding in [0, 32, 63, 127] {
      wide.prepare(0, padding).unwrap();
      assert_eq!(
        wide.slots.iter().filter(|&&v| v == ONE).count(),
        CAP - padding
      );
      for pos in 0..CAP - padding {
        step.prepare(pos, 0).unwrap();
        let row = padding + pos;
        assert_eq!(step.slots[pos], ONE);
        assert_eq!(wide.slots[pos * CAP + row], ONE);
        assert_eq!(step.cosine, wide.cosine[64 * row..64 * (row + 1)]);
        assert_eq!(step.sine, wide.sine[64 * row..64 * (row + 1)]);
        assert_eq!(step.mask[pos], [0; 2]);
        if pos < 127 {
          assert_eq!(step.mask[pos + 1], 0xfbffu16.to_le_bytes());
        }
        for head in 0..4 {
          let first = (row * 4 + head) * CAP;
          assert_eq!(step.mask, wide.mask[first..first + CAP]);
        }
      }
    }
  }
}
