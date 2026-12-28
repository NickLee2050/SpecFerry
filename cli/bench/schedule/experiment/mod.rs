//! Each arm is a separate deployment and must earn its own Decode admission.
mod compare;
mod worker;
use super::{Mode, Profile, Schedule};
use crate::common::{Report, RK_RUNS};
use clap::{Args, ValueEnum};
pub use compare::report;
use serde_json::json;
use specferry_inference::Result;
use std::{
  fs,
  os::unix::fs::{DirBuilderExt, PermissionsExt},
  path::{Path, PathBuf},
  process::Command,
};
use time::OffsetDateTime;

#[derive(Clone, Copy, ValueEnum)]
enum Template {
  RustParity,
}

#[derive(Args)]
pub struct Run {
  /// Registered experiment. Preview is the default.
  #[arg(long = "name", value_enum)]
  experiment: Template,
  /// Plan only, without probing boards or contacting remote hosts.
  #[arg(long, conflicts_with = "background")]
  dry_run: bool,
  /// Start a fresh supervised hardware run in a user systemd service.
  #[arg(long)]
  background: bool,
}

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

  fn schedule(self, dir: &Path, supervisor: PathBuf) -> Schedule {
    Schedule {
      expected_deployment: None,
      board_lock: None,
      attempt: 0,
      parity: true,
      profile: self.profile,
      mode: Mode::Grouped,
      max_group: Some(2.try_into().unwrap()),
      budget: self.seconds.try_into().unwrap(),
      supervisor: Some(supervisor),
      output: Some(dir.into()),
    }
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

impl Run {
  pub fn start(&self, repo: &Path) -> Result<Report> {
    let settings = crate::config::settings(repo)?;
    let local = settings.get("benchmark");
    let lookup = |key: &str| local?.get(key)?.as_str().map(|p| repo.join(p));
    let fixtures = lookup("fixtures");
    let mut report = Report::new(&["job", "profile", "backend", "cards", "seconds", "missing"]);
    let mut jobs = vec![];
    for arm in ARMS {
      let supervisor = lookup(arm.name);
      let ids = fixtures
        .as_ref()
        .map(|dir| dir.join(format!("{}.ids", arm.name())));
      let mut missing = vec![];
      if !supervisor.as_ref().is_some_and(|p| {
        p.metadata()
          .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
      }) {
        missing.push("supervisor");
      }
      if !ids.as_ref().is_some_and(|p| p.is_file()) {
        missing.push("fixture");
      }
      report.rows.push(
        json!({"job":arm.name,"profile":arm.name(),"backend":arm.backend,
        "cards":if arm.profile==Profile::Gemma12W4{2}else{4},"seconds":arm.seconds*2,
        "missing":missing.join(","),"supervisor":supervisor,"input":ids}),
      );
      if self.background {
        if !missing.is_empty() {
          return Err(
            format!(
              "{}: configure [benchmark] in .specferry/local.toml: {missing:?}",
              arm.name
            )
            .into(),
          );
        }
        let input = fs::read_to_string(ids.unwrap())?;
        let tokens = input
          .split_whitespace()
          .map(str::parse::<u32>)
          .collect::<std::result::Result<Vec<_>, _>>()?;
        if tokens.len() != 64 || input.lines().count() != 1 {
          return Err("Expected one 64-token fixture".into());
        }
        jobs.push((
          arm,
          supervisor.unwrap().canonicalize()?,
          input.split_whitespace().collect::<Vec<_>>().join(" "),
        ));
      }
    }
    let seconds = ARMS.iter().map(|a| 2 * a.seconds).sum::<u32>();
    report.summary = json!({"experiment":"rust-parity","preview":!self.background,
      "reserved_s":seconds,"seed":6,"input":64,"cap":16,"repeats":2});
    if !self.background {
      return Ok(report);
    }
    let id = format!(
      "parity-{}",
      OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let root = repo.join(RK_RUNS).join(&id);
    crate::common::output_dir(repo, Path::new(RK_RUNS))?;
    fs::DirBuilder::new().mode(0o700).create(&root)?;
    for name in ["control", "evidence", "results", "scratch"] {
      fs::create_dir(root.join(name))?;
    }
    fs::write(root.join("plan.toml"), plan())?;
    let mut manifest = String::new();
    let mut cmd = Command::new("systemd-run");
    cmd
      .args(["--user", "--collect", "--quiet", "--service-type=exec"])
      .arg(format!("--unit=specferry-{id}"))
      .arg(format!("--property=RuntimeMaxSec={}", seconds + 60))
      .args([
        "--property=KillMode=control-group",
        "--property=TimeoutStopSec=35",
      ])
      .arg(format!("--working-directory={}", repo.display()))
      .arg(format!(
        "--property=StandardOutput=append:{}/evidence/queue.log",
        root.display()
      ))
      .arg("--property=StandardError=inherit")
      .arg(std::env::current_exe()?)
      .arg("__parity-worker")
      .arg(&root);
    for (arm, supervisor, ids) in jobs {
      let half = arm.seconds / 2;
      let rows = format!(
        "tag\tkind\tcap\tseconds\tids\n\
        seed\tseed\t6\t{}\t{ids}\n\
        A\trequest\t16\t{half}\t{ids}\n\
        B\trequest\t16\t{half}\t{ids}\n",
        arm.seconds
      );
      fs::write(root.join(format!("control/{}.tsv", arm.name)), rows)?;
      manifest.push_str(&format!("{} {}\n", arm.name, arm.name()));
      cmd.arg(supervisor);
    }
    fs::write(root.join("control/jobs"), manifest)?;
    fs::File::create_new(root.join("evidence/tasks.tsv"))?;
    if !cmd.status()?.success() {
      return Err(format!("Service launch failed: {}", root.display()).into());
    }
    report.summary["output"] = json!(root);
    report.summary["unit"] = json!(format!("specferry-{id}"));
    Ok(report)
  }
}

pub fn work(args: Vec<PathBuf>) -> Result<()> {
  worker::run(args)
}

const TRIM: &str = "rust-parity stop after gemma-rk\n";

pub(super) fn request_trim(root: &Path, data: &serde_json::Value) -> Result<()> {
  use std::io::Write;
  let pending = data["pending"].as_array().ok_or("Missing queue state")?;
  if fs::read_to_string(root.join("plan.toml"))? != plan()
    || ARMS[2..]
      .iter()
      .any(|a| !pending.iter().any(|n| n == a.name) || data["next"] == a.name)
  {
    return Err("Both Qwen jobs must still be pending without a priority request".into());
  }
  fs::File::create_new(root.join("control/trim"))?.write_all(TRIM.as_bytes())?;
  Ok(())
}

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
