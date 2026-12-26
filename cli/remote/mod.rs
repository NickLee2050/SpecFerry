use crate::common::{Query, Report};
use clap::{Args, Subcommand};
use serde_json::json;
use std::{
  fs,
  path::{Path, PathBuf},
  process::Command,
};

#[derive(Args)]
pub struct Remote {
  #[command(subcommand)]
  action: Action,
  /// Show transport arguments without contacting a host.
  #[arg(long, global = true)]
  dry_run: bool,
}

#[derive(Subcommand)]
enum Action {
  /// Inspect compiler host free space and tools.
  Doctor,
  /// Execute a trusted model export script on the compiler host.
  Compile {
    name: String,
    script: PathBuf,
    #[arg(long)]
    scratch_mib: std::num::NonZeroU64,
    #[arg(long)]
    package_mib: std::num::NonZeroU64,
    /// Stage large exports under the remote model workspace when /tmp is constrained.
    #[arg(long)]
    home_scratch: bool,
    /// Release a newly created isolated scratch tree after verified publication.
    #[arg(long)]
    disposable: bool,
    /// Reserve memory for this worker alongside other SpecFerry workers.
    #[arg(long, default_value = "1")]
    memory_mib: std::num::NonZeroU64,
  },
  /// Download a persistent package and verify before publication.
  Fetch { name: String, output: PathBuf },
}

pub(crate) const HOST: &str = "fpga03";

// sha256sum -c alone silently accepts compiler scratch files absent from the manifest.
const VERIFY: &str = r#"
verify_package() (
  cd "$1"
  export LC_ALL=C
  test -s SHA256SUMS && test ! -e bundle.json || return 1
  find . -mindepth 1 ! -type d ! -type f -print >"$evidence/special"
  test ! -s "$evidence/special"
  find . -type f ! -path ./SHA256SUMS -printf '%P\n' | sort >"$evidence/files"
  sed -E 's/^[0-9a-f]{64}  (\.\/)?//' SHA256SUMS | sort >"$evidence/manifest"
  if ! cmp -s "$evidence/files" "$evidence/manifest"; then
    echo "Package files differ from SHA256SUMS. Check files and manifest in $evidence" >&2
    exit 1
  fi
  sha256sum --strict -c SHA256SUMS >"$evidence/verified"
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
test -s package/SHA256SUMS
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
  if find -P "$scratch" -xdev -depth -delete; then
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

impl Remote {
  pub fn run(&self, root: &Path) -> Query<Report> {
    let mut report = Report::new(&["command", "output"]);
    report.summary = json!({"host":HOST,"preview":self.dry_run});
    let run = |cmd: &mut Command| -> Query<String> {
      let command = format!("{cmd:?}");
      if self.dry_run {
        return Ok(command);
      }
      let output = cmd.output().map_err(|e| e.to_string())?;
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
    let (action, output) = match &self.action {
      Action::Doctor => (
        "doctor",
        run(ssh().arg(concat!(
          "df -Ph /tmp \"$HOME\" && getconf _NPROCESSORS_ONLN && ",
          "grep ^MemAvailable: /proc/meminfo && command -v rsync && command -v sha256sum"
        )))?,
      ),
      Action::Compile {
        name,
        script,
        scratch_mib,
        package_mib,
        home_scratch,
        disposable,
        memory_mib,
      } => {
        check_name(name)?;
        if [scratch_mib, package_mib, memory_mib]
          .iter()
          .any(|v| v.get() > u32::MAX as u64)
        {
          return Err("Resource values must fit unsigned 32-bit MiB".into());
        }
        let script = fs::File::open(script).map_err(|e| e.to_string())?;
        let mut cmd = ssh();
        let storage = if *home_scratch { "home" } else { "tmp" };
        let retention = if *disposable { "disposable" } else { "keep" };
        let script_body = format!("{VERIFY}{COMPILE}");
        let command = shlex::try_quote(&script_body).map_err(|e| e.to_string())?;
        cmd
          .arg(format!(
            "bash -c {command} -- {name} {scratch_mib} {package_mib} {storage} \
             {retention} {memory_mib}"
          ))
          .stdin(script);
        if self.dry_run {
          report
            .rows
            .push(json!({"command":"compile","output":run(&mut cmd)?}));
          return Ok(report);
        }
        let output = cmd.output().map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&output.stdout);
        if output.status.code() == Some(75)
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
        let mut sync = Command::new("rsync");
        sync
          .args([
            "-rltp",
            "--partial",
            "-e",
            "ssh -o BatchMode=yes -o ConnectTimeout=10",
          ])
          .arg(&source)
          .arg(&staging);
        let mut verify = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        verify.args(["deploy", "stage"]).arg(&staging).arg(output);
        if !self.dry_run {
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
          let copies = if dev(cache)? == dev(parent)? { 2 } else { 1 };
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
            if copies == 2 {
              break;
            }
          }
        }
        (
          "fetch",
          format!("{}\n{}", run(&mut sync)?, run(&mut verify)?),
        )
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
  let clean =
    verify("mkdir package && (cd package && echo ok >payload && sha256sum ./payload >SHA256SUMS)")?;
  let extra = verify("mkdir package/tmp && touch package/tmp/report.html")?;
  fs::remove_dir_all(&dir)?;
  assert!(clean.status.success(), "{clean:?}");
  assert!(!extra.status.success());
  assert!(String::from_utf8_lossy(&extra.stderr).contains("differ from SHA256SUMS"));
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
