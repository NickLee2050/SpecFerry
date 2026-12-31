use crate::common::{Query, Report};
use serde_json::json;
use std::{
  fs,
  path::{Path, PathBuf},
  process::Command,
};

pub(crate) enum Action {
  Inspect,
  Compile {
    name: String,
    script: PathBuf,
    scratch_mib: u64,
    package_mib: u64,
    memory_mib: u64,
  },
  Fetch {
    name: String,
    output: PathBuf,
  },
}

pub(crate) fn fetch(root: &Path, name: &str, output: &Path) -> Query<Report> {
  Action::Fetch {
    name: name.to_owned(),
    output: output.to_owned(),
  }
  .run(root)
}

pub(crate) const HOST: &str = "fpga03";

mod publication;
pub(crate) use publication::published;

// Compare every payload path and length, including unexpected compiler scratch files.
const VERIFY: &str = r#"
verify_package() (
  cd "$1"
  export LC_ALL=C
  test -s payload.tsv && test ! -e bundle.json || return 1
  find . -mindepth 1 ! -type d ! -type f -print >"$evidence/special"
  test ! -s "$evidence/special" || return 1
  find . -type f \( -name $'*\n*' -o -name $'*\t*' -o -name $'*\r*' \) -print >"$evidence/unsafe"
  test ! -s "$evidence/unsafe" || return 1
  find . -type f ! -path ./payload.tsv -printf '%s\t%P\n' | sort >"$evidence/files"
  sort payload.tsv >"$evidence/manifest"
  if ! cmp -s "$evidence/files" "$evidence/manifest"; then
    echo "Package files differ from payload.tsv. Check files and manifest in $evidence" >&2
    exit 1
  fi
  cp "$evidence/manifest" "$evidence/verified"
)
"#;

const COMPILE: &str = r#"set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
base="$HOME/models/SpecFerry"
mkdir -p "$base/packages" "$base/jobs"
dest="$base/packages/$1"
test ! -e "$dest" && test ! -L "$dest" || exit 1
root=/tmp
if [[ ${4:-} == home ]]; then root="$base/work"; mkdir -p "$root"; fi
scratch=$(mktemp -d "$root/specferry-export-XXXXXXXX")
evidence=$(mktemp -d "$base/jobs/$1-XXXXXXXX")
echo "Evidence $evidence"
echo "$scratch" >"$evidence/scratch"
exec 2>"$evidence/error.log"
reserve="$base/jobs/reservations"
mkdir -p "$reserve"
exec 9>"$reserve/lock"
flock 9
claim="$reserve/${evidence##*/}.claim"
finish() {
  code=$?
  echo "$code" >"$evidence/status"
  if [[ -f $claim ]]; then flock 9; unlink "$claim"; fi
}
trap finish EXIT
tmp_need=$2
home_need=$3
if [[ $4 == home ]]; then home_need=$(($2+$3)); tmp_need=0; fi
mem_need=$6
slots=1
defer() { echo "SpecFerry admission deferred: $1"; exit 75; }
for other in "$reserve"/*.claim; do
  [[ -f $other ]] || continue
  read -r t h m <"$other"
  slots=$((slots+1))
  tmp_need=$((tmp_need+t))
  home_need=$((home_need+h))
  mem_need=$((mem_need+m))
done
processors=$(getconf _NPROCESSORS_ONLN)
(( slots <= processors )) || defer cpu
awk -v need="$mem_need" '/MemAvailable:/ {found=1; ok=$2 >= need*1024} END{exit !(found&&ok)}' \
  /proc/meminfo || defer memory
df -Pm "$scratch" "$base" >"$evidence/space"
check(){ df -Pm "$1" | awk -v need="$2" 'NR==2 { exit $4 < need }' || defer storage; }
if [[ $(stat -c %d "$scratch") == $(stat -c %d "$base") ]]; then
  check "$base" "$((tmp_need+home_need))"
else
  check /tmp "$tmp_need"
  check "$base" "$home_need"
fi
if [[ $4 == home ]]; then echo "0 $(($2+$3)) $6"; else echo "$2 $3 $6"; fi >"$claim"
flock -u 9
cat >"$evidence/job.sh"
cd "$scratch"
export SPECFERRY_MODELS="$base/sources"
bash -eu -o pipefail "$evidence/job.sh" 9>&- >"$evidence/build.log"
test -s package/payload.tsv
test ! -L package
staged=$(mktemp -d "$base/packages/.$1-XXXXXXXX")
echo "$staged" >"$evidence/staging"
cp -a package/. "$staged/"
verify_package "$staged"
mv -Tn "$staged" "$dest"
test ! -e "$staged"
echo "$dest"
if [[ $5 == disposable ]]; then
  cd "$evidence"
  test -d "$scratch" && test ! -L "$scratch"
  [[ $scratch == "$root"/specferry-export-???????? ]]
  du -sk "$scratch" >"$evidence/scratch-kib"
  if find -P "$scratch" -xdev -depth -delete; then
    cp "$evidence/scratch-kib" "$evidence/reclaimed-kib"
    echo "Scratch released"
  else
    echo "Scratch cleanup failed: $scratch" > cleanup-error
    exit 1
  fi
fi
"#;

fn check_name(name: &str) -> Query<()> {
  if name.is_empty()
    || name.starts_with(['.', '-'])
    || !name
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
  {
    return Err("Expected a simple package identifier".into());
  }
  Ok(())
}

fn ssh() -> Command {
  let mut cmd = Command::new("ssh");
  cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]);
  cmd
}

/// NUL-delimited relative path, weight sizes and compiler HTML. No code is loaded from a report.
pub(crate) fn compiler_reports(key: &str) -> Query<Vec<u8>> {
  check_name(key)?;
  let script = r#"set -euo pipefail
export LC_ALL=C
path="$HOME/models/SpecFerry/packages/$1"
[[ -d "$path" && ! -L "$path" ]]
cd "$path"
test -s payload.tsv
find . -type f -name model_report.html -print0 | sort -z |
while IFS= read -r -d '' report; do
  test "$(stat -c %s "$report")" -le 1048576 || {
    echo "Oversized compiler report: $report" >&2
    exit 1
  }
  name=$(dirname -- "$report")
  printf '%s\0' "$name"
  find "$name" -maxdepth 1 -type f \
    \( -name model.weight -o -name 'weights-[0-9]*' \) -printf '%s\n' | sort -n
  printf '\0'
  cat -- "$report"
  printf '\0'
done"#;
  let quoted = shlex::try_quote(script).map_err(|e| e.to_string())?;
  let cmd = format!("bash -c {quoted} -- {key}");
  let output = transfer_output(ssh().arg(cmd), |s| {
    std::thread::sleep(std::time::Duration::from_secs(s))
  })?;
  if !output.status.success() {
    return Err(format!(
      "Remote report lookup failed for {key}: {} {}",
      output.status,
      String::from_utf8_lossy(&output.stderr)
    ));
  }
  Ok(output.stdout)
}

/// An exit record belongs to the remote shell and does not prove local publication.
pub(crate) fn inspect_attempt(key: &str) -> Query<Report> {
  check_name(key)?;
  let script = r#"set -eu
cd "$HOME/models/SpecFerry/jobs"
for dir in "$1"-????????; do
  [[ -d "$dir" && ! -L "$dir" ]] || continue
  status=unknown
  if [[ -s "$dir/status" ]]; then read -r status <"$dir/status"; fi
  bytes=0
  if [[ -f "$dir/build.log" ]]; then bytes=$(stat -c %s "$dir/build.log"); fi
  printf '%s\t%s\t%s\n' "$dir" "$status" "$bytes"
done"#;
  let quoted = shlex::try_quote(script).map_err(|e| e.to_string())?;
  let out = ssh()
    .arg(format!("bash -c {quoted} -- {key}"))
    .output()
    .map_err(|e| e.to_string())?;
  if !out.status.success() {
    return Err(format!(
      "Remote lookup failed: {}",
      String::from_utf8_lossy(&out.stderr)
    ));
  }
  let mut report = Report::new(&["evidence", "exit", "log_bytes"]);
  report.summary = json!({"host":HOST,"key":key,"scope":"remote evidence only"});
  for line in String::from_utf8_lossy(&out.stdout).lines() {
    let fields: Vec<_> = line.split('\t').collect();
    let [dir, status, bytes] = fields.as_slice() else {
      return Err("Invalid remote status".into());
    };
    report.rows.push(json!({"evidence":dir,"exit":status,
      "log_bytes":bytes.parse::<u64>().map_err(|e|e.to_string())?}));
  }
  if report.rows.is_empty() {
    report
      .warnings
      .push("No attempt record. Verify the remote host before retrying".into());
  }
  Ok(report)
}

// Only remote reads and rsync are repeatable. Compilation has a separate
// publication check and must never be resubmitted on an ambiguous disconnect.
fn transfer_output(cmd: &mut Command, delay: impl Fn(u64)) -> Query<std::process::Output> {
  let mut backoff = [30, 120, 300].into_iter();
  loop {
    let out = cmd.output().map_err(|e| e.to_string())?;
    let transport = matches!(out.status.code(), Some(255))
      || (cmd.get_program() == "rsync" && matches!(out.status.code(), Some(10 | 30 | 35)));
    let Some(seconds) = backoff.next().filter(|_| transport) else {
      return Ok(out);
    };
    eprintln!(
      "Transfer interrupted ({}). Retrying in {seconds}s",
      out.status
    );
    delay(seconds);
  }
}

#[test]
fn transfer_retries_only_connection_failures_and_stops_after_three_retries() {
  use std::cell::RefCell;
  for (code, expected) in [(1, vec![]), (0, vec![]), (255, vec![30, 120, 300])] {
    let delays = RefCell::new(Vec::new());
    let output = transfer_output(
      Command::new("sh").args(["-c", &format!("exit {code}")]),
      |s| delays.borrow_mut().push(s),
    )
    .unwrap();
    assert_eq!(output.status.code(), Some(code));
    assert_eq!(*delays.borrow(), expected);
  }
}

impl Action {
  pub fn run(&self, root: &Path) -> Query<Report> {
    let mut report = Report::new(&["command", "output"]);
    report.summary = json!({"host":HOST,"preview":false});
    let run = |cmd: &mut Command| -> Query<String> {
      let output = if matches!(self, Action::Fetch { .. })
        && matches!(cmd.get_program().to_str(), Some("ssh" | "rsync"))
      {
        transfer_output(cmd, |s| {
          std::thread::sleep(std::time::Duration::from_secs(s))
        })?
      } else {
        cmd.output().map_err(|e| e.to_string())?
      };
      let text = String::from_utf8_lossy(&output.stdout);
      if !output.status.success() {
        return Err(format!(
          "{}: {}\n{text}{}",
          cmd.get_program().to_string_lossy(),
          output.status,
          String::from_utf8_lossy(&output.stderr)
        ));
      }
      Ok(text.trim().to_owned())
    };
    let (action, output) = match self {
      Action::Inspect => (
        "doctor",
        run(ssh().arg(concat!(
          "df -Ph /tmp \"$HOME\" && getconf _NPROCESSORS_ONLN && ",
          "grep ^MemAvailable: /proc/meminfo && command -v rsync && command -v find"
        )))?,
      ),
      Action::Compile {
        name,
        script,
        scratch_mib,
        package_mib,
        memory_mib,
      } => {
        check_name(name)?;
        if [scratch_mib, package_mib, memory_mib]
          .iter()
          .any(|v| **v == 0 || **v > u32::MAX as u64)
        {
          return Err("Resource values must be positive 32-bit MiB counts".into());
        }
        let input = fs::File::open(script).map_err(|e| e.to_string())?;
        let mut cmd = ssh();
        let script_body = format!("{VERIFY}{COMPILE}");
        let command = shlex::try_quote(&script_body).map_err(|e| e.to_string())?;
        cmd
          .arg(format!(
            "bash -c {command} -- {name} {scratch_mib} {package_mib} tmp \
             disposable {memory_mib}"
          ))
          .stdin(input);
        let output = cmd.output().map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&output.stdout);
        if output.status.code() == Some(255)
          && text.lines().any(|line| line.starts_with("Evidence "))
          && publication::after_disconnect(name, script)?
        {
          report
            .warnings
            .push("SSH disconnected. Confirmed the original publication.".into());
          report.summary["recovered"] = json!(true);
        } else if output.status.code() == Some(75)
          && text
            .lines()
            .any(|s| s.starts_with("SpecFerry admission deferred: "))
        {
          report.summary["deferred"] = json!(true);
          report.errors.push(text.trim().to_owned());
        } else if !output.status.success() {
          return Err(format!(
            "ssh: {}\n{text}{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
          ));
        }
        ("compile", text.trim().to_owned())
      }
      Action::Fetch { name, output } => {
        check_name(name)?;
        if !crate::common::repository(root) {
          return Err("Fetch requires a SpecFerry checkout".into());
        }
        if output.try_exists().map_err(|e| e.to_string())? {
          return Err("Expected a fresh destination".into());
        }
        let source = format!("{HOST}:models/SpecFerry/packages/{name}/");
        let relative = Path::new(".cache/transfers").join(name);
        let staging = root.join(&relative);
        let lock_dir = Path::new(".cache/transfers/.locks");
        crate::common::output_dir(root, lock_dir).map_err(|e| e.to_string())?;
        let _lock = crate::common::storage::lock(&root.join(lock_dir).join(name), false)
          .map_err(|e| format!("Cannot lock transfer {name}: {e}"))?;
        let fresh = !staging.try_exists().map_err(|e| e.to_string())?;
        let install;
        let mut sync = Command::new("rsync");
        sync
          .args([
            "-rltp",
            "--partial",
            "--timeout=180",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=10",
          ])
          .arg(&source)
          .arg(&staging);
        {
          let (parent, cache) = (
            output
              .parent()
              .filter(|p| !p.as_os_str().is_empty())
              .unwrap_or(Path::new(".")),
            staging.parent().unwrap(),
          );
          crate::common::output_dir(root, &relative).map_err(|e| e.to_string())?;
          let estimate = run(ssh().arg(format!(
            "du -sm --apparent-size models/SpecFerry/packages/{name}"
          )))?;
          let size = estimate
            .split_whitespace()
            .next()
            .ok_or("Missing remote size")?
            .parse::<u64>()
            .map_err(|e| e.to_string())?;
          use std::os::unix::fs::MetadataExt;
          let dev = |p: &Path| fs::metadata(p).map(|m| m.dev()).map_err(|e| e.to_string());
          let same_device = dev(cache)? == dev(parent)?;
          install = fresh && same_device;
          let copies = if same_device && !install { 2 } else { 1 };
          for dir in [cache, parent] {
            let space = run(
              Command::new("df")
                .args(["--output=avail", "-m", "--"])
                .arg(dir),
            )?;
            let free = space
              .lines()
              .last()
              .ok_or("Missing free space")?
              .trim()
              .parse::<u64>()
              .map_err(|e| e.to_string())?;
            if free < copies * size + 4096 {
              return Err("Insufficient transfer headroom".into());
            }
            if same_device {
              break;
            }
          }
        }
        let result = run(&mut sync)?;
        if install {
          crate::deploy::install_transfer(&staging, output).map_err(|e| e.to_string())?;
        } else {
          crate::deploy::stage(&staging, output).map_err(|e| e.to_string())?;
        }
        report.summary["transfer"] = json!(if install { "rename" } else { "copy" });
        ("fetch", result)
      }
    };
    report.rows.push(json!({"command":action,"output":output}));
    Ok(report)
  }
}

#[test]
fn package_identifiers_stay_in_the_selected_directory() {
  assert!(check_name("qwen4-w6").is_ok());
  for name in ["", "..", "--arg", "a/b", "a;b", "$(id)"] {
    assert!(check_name(name).is_err());
  }
}

#[test]
fn remote_publication_rejects_unlisted_compiler_output() -> std::io::Result<()> {
  let dir = std::env::temp_dir().join(format!("sf-remote-{}", std::process::id()));
  fs::create_dir(&dir)?;
  let verify = |setup: &str| {
    Command::new("bash")
      .current_dir(&dir)
      .args([
        "-ec",
        &format!("{VERIFY}evidence=$PWD\n{setup}\nverify_package package"),
      ])
      .output()
  };
  let clean = verify(
    "mkdir package && (cd package && echo ok >payload && printf '3\\tpayload\\n' >payload.tsv)",
  )?;
  let extra = verify("mkdir package/tmp && touch package/tmp/report.html")?;
  fs::remove_dir_all(&dir)?;
  assert!(clean.status.success(), "{clean:?}");
  assert!(!extra.status.success());
  assert!(String::from_utf8_lossy(&extra.stderr).contains("differ from payload.tsv"));
  Ok(())
}

#[test]
fn resource_rejection_does_not_enter_the_compiler() -> std::io::Result<()> {
  let dir = std::env::temp_dir().join(format!("sf-reservation-{}", std::process::id()));
  fs::create_dir(&dir)?;
  // Use the temporary test home for both filesystems and request more memory than available.
  let result = Command::new("bash")
    .env("HOME", &dir)
    .args([
      "-c",
      &format!("{VERIFY}{COMPILE}"),
      "--",
      "mock",
      "2",
      "1",
      "home",
      "disposable",
      "4294967295",
    ])
    .output()?;
  let jobs = dir.join("models/SpecFerry/jobs");
  let compiled = fs::read_dir(jobs)?
    .flatten()
    .any(|e| e.path().join("job.sh").exists());
  fs::remove_dir_all(&dir)?;
  assert_eq!(result.status.code(), Some(75), "{result:?}");
  assert!(String::from_utf8_lossy(&result.stdout).contains("admission deferred: memory"));
  assert!(!compiled);
  Ok(())
}
