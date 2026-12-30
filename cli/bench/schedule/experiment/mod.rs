//! Read-only support for archived C++ / Rust comparisons.
mod compare;
use super::Profile;
pub use compare::report;
use specferry_inference::Result;
use std::{fs, path::Path};

#[derive(Clone, Copy)]
struct Arm {
  name: &'static str,
  profile: Profile,
  backend: &'static str,
  seconds: u32,
}

const ARMS: [Arm; 4] = [
  Arm {
    name: "gemma-control",
    profile: Profile::Gemma12W4,
    backend: "cpp",
    seconds: 330,
  },
  Arm {
    name: "gemma-rk",
    profile: Profile::Gemma12W4,
    backend: "rust",
    seconds: 330,
  },
  Arm {
    name: "qwen-control",
    profile: Profile::Qwen4W6,
    backend: "cpp",
    seconds: 460,
  },
  Arm {
    name: "qwen-rk",
    profile: Profile::Qwen4W6,
    backend: "rust",
    seconds: 460,
  },
];

impl Arm {
  fn name(self) -> &'static str {
    self.profile.name()
  }
}

fn plan() -> String {
  let mut text =
    String::from("experiment = \"rust-parity\"\ninput = 64\nseed = 6\ncap = 16\nrepeat = 2\n");
  for arm in ARMS {
    text.push_str(&format!(
      "\n[[jobs]]\nname = {:?}\nprofile = {:?}\nbackend = {:?}\nseconds = {}\n",
      arm.name,
      arm.name(),
      arm.backend,
      arm.seconds * 2
    ));
  }
  text
}

const TRIM: &str = "rust-parity stop after gemma-rk\n";

fn trimmed(root: &Path) -> Result<bool> {
  let path = root.join("control/trim");
  if !path.try_exists()? {
    return Ok(false);
  }
  if fs::read_to_string(path)? != TRIM {
    return Err("Invalid trim request".into());
  }
  Ok(true)
}

// The first worker recognized only pause and logged it as a failed dispatch.
// Accept only this precise stop, with both released subqueues and no Qwen start.
pub(crate) fn legacy_trim(root: &Path) -> bool {
  let matches = |file: &str, expected: &str| {
    fs::read_to_string(root.join(file)).is_ok_and(|v| v.trim() == expected.trim())
  };
  matches("control/pause", TRIM)
    && matches("control/halt", "qwen-control: control/pause")
    && matches("plan.toml", &plan())
    && ARMS[..2].iter().all(|a| {
      let dir = root.join("results").join(a.name);
      dir.join("evidence/drained").is_file()
        && matches!(dir.join("control/halt").try_exists(), Ok(false))
    })
    && ARMS[2..]
      .iter()
      .all(|a| matches!(root.join("results").join(a.name).try_exists(), Ok(false)))
}
