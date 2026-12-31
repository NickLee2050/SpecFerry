use assert_cmd::cargo::cargo_bin_cmd;
use serde_json::{json, Value};
use specferry::common::{locate, Options, Report};
use specferry_supervise::np101::{identity, package::PROGRAM, save, SUPERVISOR};
use std::fs;
use std::path::{Path, PathBuf};

mod np101_fixture;

#[test]
fn location_and_truncation() {
  let root = locate(None).unwrap();
  assert!(root.join("cli/Cargo.toml").is_file());
  assert!(locate(Some(&root.join("nonexistent input"))).is_err());
  let mut report = Report::new(&["case"]);
  report.rows = vec![json!({"case":null}), json!({"case":2})];
  let mut buf = Vec::new();
  report
    .write(
      &Options {
        json: true,
        limit: std::num::NonZeroUsize::new(1),
        ..Default::default()
      },
      &mut buf,
    )
    .unwrap();
  let parsed: Value = serde_json::from_slice(&buf).unwrap();
  assert_eq!(parsed["omitted"], 1);
  assert_eq!(parsed["rows"], json!([{"case":null}]));
}

fn root() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR"))
    .parent()
    .unwrap()
    .into()
}

fn query(path: &Path, args: &[&str], exit: i32) -> Value {
  let result = cargo_bin_cmd!()
    .args(args)
    .arg("--location")
    .arg(path)
    .arg("--json")
    .assert()
    .code(exit);
  let output = result.get_output();
  if output.stdout.is_empty() {
    assert_ne!(exit, 0);
    return Value::Null;
  }
  serde_json::from_slice(&output.stdout).unwrap()
}

struct Scratch(PathBuf, Option<tempfile::TempDir>);
impl Scratch {
  fn new(name: &str) -> Self {
    // Exercise paths with spaces even when the host's temporary root has none.
    let dir = tempfile::Builder::new()
      .prefix(&format!("sf fixture {name} "))
      .tempdir()
      .unwrap();
    Self(dir.path().to_owned(), Some(dir))
  }
  fn write(&self, name: &str, data: &str) {
    let file = self.0.join(name);
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(file, data).unwrap();
  }
}
impl Drop for Scratch {
  fn drop(&mut self) {
    // A cleanup failure must fail this test, including when the runner reuses the process.
    self.1.take().unwrap().close().unwrap();
  }
}

#[test]
fn jobs_across_queues_are_read_only_and_count_matches_before_limits() {
  let tree = Scratch::new("job-sources");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  run(
    &[
      "bench",
      "operator",
      "--name",
      "gemm",
      "--target",
      "native",
      "--enqueue",
      "--job-name",
      "trial",
    ],
    0,
  );
  let plan = ".cache/rk1828/test";
  tree.write(&format!("{plan}/evidence/plan"), "trial\nother\n");
  tree.write(&format!("{plan}/evidence/trial.failed"), "invalid input");
  let version = run(
    &["manage", "queues", "--name", "live", "--observe", plan],
    0,
  )["summary"]["version"]
    .clone();
  let jobs = |args: &[&str], code| run(&[&["manage", "jobs"][..], args].concat(), code);
  let result = jobs(&["--in-queue", "live,bench,live", "--name", "trial"], 0);
  assert_eq!(result["summary"]["counts"], json!({"pending":1,"failed":1}));
  assert_eq!(result["rows"][0]["queue"], "live");
  assert_eq!(result["rows"][0]["queue_owner"], "external");
  assert_eq!(result["rows"][1]["queue_owner"], "workflow");
  assert_eq!(result["rows"][0]["release_confirmed"], false);
  assert!(result["rows"][1]["release_confirmed"].is_null());
  let totals = jobs(
    &[
      "--all-queues",
      "--state",
      "pending",
      "--summary",
      "--limit",
      "1",
    ],
    0,
  );
  assert_eq!(totals["summary"]["matched"], 2);
  assert_eq!(totals["omitted"], 1);
  assert_eq!(totals["rows"][0]["pending"], 1);
  for key in ["live", "bench", "live,bench"] {
    let empty = jobs(
      &[
        "--in-queue",
        key,
        "--running",
        "--fields",
        "queue,job,state,release_confirmed",
      ],
      0,
    );
    assert_eq!(empty["total"], 0);
  }
  let partial = jobs(&["--in-queue", "missing,live", "--failed"], 1);
  assert_eq!(partial["incomplete"], true);
  assert_eq!(partial["total"], 1);
  jobs(
    &["--in-queue", "live,bench", "--name", "trial", "--cancel"],
    1,
  );
  jobs(&["--all-queues", "--name", "trial", "--cancel"], 1);
  let pending = jobs(&["--name", "trial"], 0);
  assert_eq!(pending["summary"]["version"], version);
  assert_eq!(pending["rows"][0]["state"], "pending");
}

#[test]
fn shell_settings_are_optional_and_quote_local_paths() {
  let tree = Scratch::new("shell");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  let defaults = query(&tree.0, &["manage", "env", "--paths"], 0);
  tree.write(
    ".specferry/local.toml",
    include_str!("../../../.specferry/local.example.toml"),
  );
  assert_eq!(defaults, query(&tree.0, &["manage", "env", "--paths"], 0));
  let value = "rust's $(exit 1) $HOME";
  let exports = cargo_bin_cmd!()
    .current_dir(&tree.0)
    .args([
      "manage",
      "env",
      "--shell",
      "--set",
      &format!("cargo_home={value}"),
    ])
    .assert()
    .success();
  let script = std::str::from_utf8(&exports.get_output().stdout).unwrap();
  assert_cmd::Command::new("sh")
    .arg("-c")
    .arg(format!(
      r#"{script}test "$CARGO_HOME" = "$1" && case "$PATH" in
        "$2/build:$2:"*) exit 0 ;;
        *) exit 1 ;;
      esac"#
    ))
    .arg("sh")
    .arg(tree.0.join(value))
    .arg(&tree.0)
    .assert()
    .success();
  query(&tree.0, &["manage", "env", "--shell"], 2);
}

#[test]
fn layout_reports_loose_files_without_scanning_evidence() {
  let tree = Scratch::new("layout");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  tree.write(".cache/rk1828/check/halt", "keep");
  tree.write(".cache/work/loose.md", "");
  tree.write("build/runtime/host/default/release/test", "");
  tree.write("build/intermediate/specferry", "");
  std::os::unix::fs::symlink("intermediate/specferry", tree.0.join("build/specferry")).unwrap();
  tree.write(".cache/build/workflow/job/specferry", "");
  tree.write("build/experiment/test", "");
  tree.write("build/tmp.log", "");
  let result = query(&tree.0, &["manage", "workspace"], 0);
  assert_eq!(result["summary"]["review"], 3);
  assert_eq!(result["rows"][0]["path"], ".cache/work/loose.md");
  assert_eq!(result["rows"][1]["path"], "build/experiment");
  assert_eq!(result["rows"][2]["path"], "build/tmp.log");
  assert!(tree.0.join("build/tmp.log").exists());
  std::os::unix::fs::symlink("rk1828", tree.0.join(".cache/reports")).unwrap();
  let linked = query(&tree.0, &["manage", "workspace"], 0);
  assert_eq!(linked["rows"][0]["reason"], "link not followed");
  let entry = tree.0.join("build/specferry");
  fs::remove_file(&entry).unwrap();
  std::os::unix::fs::symlink("intermediate/cargo/debug/specferry", &entry).unwrap();
  let legacy = query(&tree.0, &["manage", "workspace"], 0);
  assert!(legacy["rows"]
    .as_array()
    .unwrap()
    .iter()
    .any(|r| r["path"] == "build/specferry"));
  query(&tree.0, &["manage", "workspace", "--publish-cli"], 2);
  assert_eq!(
    fs::read_link(entry).unwrap(),
    Path::new("intermediate/cargo/debug/specferry")
  );
}

#[test]
fn cli_usage_and_discovery() {
  for args in [
    vec!["analyze", "performance", "--limit", "0"],
    vec!["manage", "jobs", "--json", "--verbose"],
    vec![
      "analyze",
      "performance",
      "--view",
      "compare",
      "--backend",
      "session",
    ],
    vec![
      "analyze",
      "performance",
      "--view",
      "compare",
      "--precision",
      "w6,W6A16",
    ],
  ] {
    cargo_bin_cmd!().args(args).assert().code(2);
  }
  let result = cargo_bin_cmd!()
    .current_dir(root().join("docs"))
    .args([
      "analyze",
      "performance",
      "--model",
      "qwen4-9b-a3b",
      "--input",
      "99999",
      "--json",
    ])
    .assert()
    .success();
  let value: Value = serde_json::from_slice(&result.get_output().stdout).unwrap();
  assert_eq!(value["total"], 0);
  let unknown_model = query(
    &root(),
    &["analyze", "performance", "--model", "missing"],
    1,
  );
  let unknown_path = query(&root().join("unknown"), &["analyze", "performance"], 1);
  for error in [unknown_model, unknown_path] {
    assert_eq!(error["incomplete"], true);
    assert_eq!(error["summary"]["exit_code"], 1);
    assert!(error["messages"]["errors"][0].is_string());
  }
}

#[test]
fn published_ledger() {
  let report = query(&root(), &["analyze", "performance", "--limit", "1"], 0);
  assert_eq!(report["total"], 154);
  assert_eq!(
    report["summary"]["scopes"],
    json!({"repeated":45,"single":91,"diagnostic":14,"excluded-capacity":4})
  );
  let report = query(
    &root(),
    &[
      "analyze",
      "performance",
      "--view",
      "compare",
      "--model",
      "qwen3.5-0.8b",
      "--backend",
      "specferry,session",
      "--precision",
      "w6",
    ],
    0,
  );
  let rows = report["rows"].as_array().unwrap();
  let short = rows.iter().find(|r| r["input"] == 64).unwrap();
  assert_eq!(short["use"], "external-reference");
  assert!((short["ttft_x"].as_f64().unwrap() - 53.732).abs() < 0.001);
  assert!((short["decode_x"].as_f64().unwrap() - 7.784).abs() < 0.001);
  let long = rows.iter().find(|r| r["input"] == 896).unwrap();
  assert!(long["decode_x"].is_null());
  assert!(long["reason"].is_string());
}

#[rstest::rstest]
#[case::soc("soc", 64, 39.00670531, 0.9073105339550418)]
#[case::ep("ep", 16, 6.971383371, 2.2719253749796136)]
fn real_np101_timings(
  #[case] mode: &str,
  #[case] n: usize,
  #[case] ttft: f64,
  #[case] decode: f64,
) {
  let path = root().join("tests/fixtures/specferry").join(mode);
  let report = query(&path, &["analyze", "performance"], 0);
  let target = format!("np101-{mode}");
  let measured = query(&path, &["analyze", "performance", "--target", &target], 0);
  assert_eq!(measured["rows"][0]["target"], target);
  assert_eq!(measured["rows"][0]["ttft_s"], report["rows"][0]["ttft_s"]);
  assert_eq!(
    measured["rows"][0]["decode_tok_s"],
    report["rows"][0]["decode_tok_s"]
  );
  let row = &report["rows"][0];
  assert_eq!(row["backend"], mode);
  assert_eq!(row["output"], n);
  assert_eq!(row["ttft_s"], ttft);
  assert!((row["decode_tok_s"].as_f64().unwrap() - decode).abs() < 1e-6);
}

#[test]
fn np101_reads_each_measured_repeat_before_the_summary() {
  let run = Scratch::new("repeats");
  run.write("result.json", "{}");
  for name in ["measured.0", "measured.1.0", "measured.1.1"] {
    run.write(
      &format!("board/native/{name}.json"),
      r#"{"tokens":[1],"total_seconds":1,"first_token_seconds":1}"#,
    );
  }
  for name in [
    "warmup.1.0",
    "measured.1.",
    "measured.1.x",
    "measured.1.2.3",
  ] {
    run.write(&format!("board/native/{name}.json"), "{}");
  }
  let report = query(&run.0, &["analyze", "performance"], 0);
  assert_eq!(report["total"], 3);
  assert_eq!(report["incomplete"], false);
}

#[test]
fn preserves_valid_rows_after_failure() {
  let d = Scratch::new("timing");
  d.write(
    "measured.0.json",
    r#"{"tokens":[1],"total_seconds":1,"first_token_seconds":1,"stop_reason":"eos"}"#,
  );
  d.write(
    "measured.1.json",
    r#"{"tokens":[1,2],"total_seconds":1,"first_token_seconds":1}"#,
  );
  d.write("measured.2.json", "{");
  let x = query(&d.0, &["analyze", "performance"], 1);
  assert_eq!(x["incomplete"], true);
  assert_eq!(x["total"], 1);
  assert_eq!(x["rows"][0]["output_tok_s"], 1.0);
  assert!(x["rows"][0]["decode_tok_s"].is_null());
}

const RESULTS_HEADER: &str = concat!(
  "model\tbackend\tdecoder\tinput\tcapacity\tcap\toutput\tstop\truns\tscope\t",
  "ttft_s\twall_s\toutput_tok_s\tdecode_tok_s\tsource\trequest_id\n",
);

#[test]
fn no_implicit_request_identity() {
  let d = Scratch::new("paired");
  let head = RESULTS_HEADER;
  let row = "M\tSpecFerry\tw4\t3\t64\t2\t2\teos\t1\tsingle\t1\t2\t1\t1\tS\t";
  let args = [
    "analyze",
    "performance",
    "--view",
    "compare",
    "--precision",
    "w4,w6",
  ];
  let file = d.0.join("pair.tsv");
  let candidate = row.replace("w4", "w6");
  d.write("pair.tsv", &format!("{head}{row}\n{candidate}\n"));
  assert_eq!(
    query(&file, &args, 0)["rows"][0]["reason"],
    "missing request_id"
  );
  d.write(
    "pair.tsv",
    &format!("{head}{row}A\n{candidate}A\n{candidate}A\n"),
  );
  assert_eq!(
    query(&file, &args, 0)["rows"][0]["reason"],
    "ambiguous candidate"
  );
  d.write("pair.tsv", &format!("{head}{row}A\n{candidate}A\n"));
  let missing = query(&file, &args, 0);
  assert!(missing["rows"][0]["ttft_x"].is_null());
  assert_eq!(missing["summary"]["matched"], 0);
  let extra = concat!(
    "compile_backend\texecution_backend\tquality\tnumerics\trelease\ttiming_valid\t",
    "deployment\tpath\tplacement\tpolicy\twidth",
  );
  let proof = "specferry\tspecferry\tpassed\tpassed\tverified\ttrue\tbuild\tnative\t0\tgreedy\t1";
  let head = format!("{}\t{extra}\n", head.trim_end());
  d.write(
    "pair.tsv",
    &format!("{head}{row}A\t{proof}\n{candidate}A\t{proof}\n"),
  );
  assert_eq!(query(&file, &args, 0)["rows"][0]["ttft_x"], 1.0);
  d.write(
    "pair.tsv",
    &format!(
      "{head}{row}A\t{proof}\n{}A\t{proof}\n",
      candidate.replace("single", "diagnostic")
    ),
  );
  assert!(query(&file, &args, 0)["rows"][0]["ttft_x"].is_null());
}

#[test]
fn final_event_and_fault_hold() {
  let d = Scratch::new("events");
  d.write("control/jobs", "a build\na build\nb build\n");
  d.write(
    "evidence/tasks.tsv",
    concat!(
      "2026-12-20T00:00:00Z\ta\tincomplete\t1\n",
      "2026-12-20T00:01:00Z\ta\trunning\t0\n",
      "2026-12-20T00:02:00Z\ta\tdone\t0\n",
      "2026-12-20T00:03:00Z\tb\tdeferred\t1\n",
      "2026-12-20T00:04:00Z\tb\trunni"
    ),
  );
  d.write("control/halt", "");
  let report = query(&d.0, &["manage", "jobs", "--status"], 0);
  assert_eq!(report["warnings"], 1);
  assert_eq!(report["summary"]["controller"], "held");
  assert_eq!(report["summary"]["counts"], json!({"done":1,"deferred":1}));
  assert!(report["summary"]["eta"].is_null());
  let missing = query(&d.0, &["manage", "jobs", "--log", "--name", "b"], 1);
  assert_eq!(missing["incomplete"], true);
}

#[test]
fn recovery_is_independent_of_success() {
  let d = Scratch::new("health");
  d.write("result.json", r#"{"clean":true}"#);
  assert_eq!(
    query(&d.0, &["manage", "jobs", "--status"], 0)["summary"]["recovery"],
    "unknown"
  );
  d.write("np101-recovery-required.json", r#"{"reason":"test"}"#);
  d.write("preflight.json", r#"{"passed":true}"#);
  d.write("incident.json", r#"{"reason":"fault"}"#);
  d.write("health.json", r#"{"clean":false}"#);
  let report = query(&d.0.join("result.json"), &["manage", "jobs", "--status"], 0);
  let archived = query(
    &d.0,
    &["manage", "env", "--target", "np101-soc", "--show"],
    0,
  );
  assert_eq!(archived["summary"]["recovery"], "required");
  assert_eq!(report["total"], 5);
  assert_eq!(report["summary"]["recovery"], "required");
  d.write("np101-recovery-required.json", "{");
  assert_eq!(
    query(&d.0, &["manage", "jobs", "--status"], 1)["summary"]["recovery"],
    "required"
  );
}

#[test]
fn bounded_log_groups() {
  let d = Scratch::new("tail");
  d.write(
    "native.log",
    &format!(
      "{}\n2026-12-20T00:00:00Z error X\ninfo\n2026-12-20T00:01:00Z error X\n",
      "error".repeat(15000)
    ),
  );
  let report = query(
    &d.0,
    &["manage", "jobs", "--log", "--errors", "--tail", "3"],
    0,
  );
  assert_eq!(report["total"], 1);
  assert_eq!(report["summary"]["ranges"].as_array().unwrap().len(), 1);
  assert_eq!(report["rows"][0]["count"], 2);
  assert_eq!(report["rows"][0]["last_time"], "2026-12-20T00:01:00Z");
  assert!(report["rows"][0]["byte"].as_u64().unwrap() > 65536);
  assert_eq!(
    query(&d.0, &["manage", "jobs", "--log", "--tail", "2"], 0)["total"],
    2
  );
}

#[cfg(unix)]
#[test]
fn logs_cannot_follow_external_links() {
  let d = Scratch::new("links");
  d.write("queue/control/jobs", "job compile\n");
  d.write(
    "queue/evidence/tasks.tsv",
    "2026-12-20T00:01:00Z\tjob\tfailed\t1\n",
  );
  d.write("outside.log", "must not appear");
  std::os::unix::fs::symlink(d.0.join("outside.log"), d.0.join("queue/evidence/job.log")).unwrap();
  assert_eq!(
    query(&d.0.join("queue"), &["manage", "jobs", "--log"], 1)["total"],
    0
  );
}

#[test]
fn estimate_requires_consistent_serial_evidence() {
  let d = Scratch::new("estimate");
  d.write("control/jobs", "a run\nb run\nc run\nd run\n");
  let mut events = String::from("2026-12-20T00:00:00Z\tqueue\tstarted\t123\n");
  for (i, name) in ["a", "b", "c"].iter().enumerate() {
    events += &format!(
      "2026-12-20T00:0{i}:00Z\t{name}\trunning\t0\n2026-12-20T00:0{i}:10Z\t{name}\tdone\t0\n"
    );
  }
  d.write("evidence/tasks.tsv", &events);
  assert_eq!(
    query(&d.0, &["manage", "jobs", "--status"], 0)["summary"]["eta"]["remaining_s"],
    10.0
  );
  d.write("control/jobs", "a run\nb run\nc run\nd build\n");
  assert!(query(&d.0, &["manage", "jobs", "--status"], 0)["summary"]["eta"].is_null());
}

#[test]
fn cross_platform_requires_same_request_and_timing() {
  let d = Scratch::new("cross");
  let row = "M\tSpecFerry\tW6A16\t3\t64\t2\t2\teos\t1\tsingle\t1\t2\t1\t1\tS\tR\n";
  d.write("runs.tsv", &format!("{RESULTS_HEADER}{row}"));
  let np = json!({
    "model": "M",
    "decoder": "W6A16",
    "input_tokens": 3,
    "capacity": 64,
    "max_new_tokens": 2,
    "generated_tokens": 2,
    "stop_reason": "eos",
    "first_token_seconds": 2,
    "total_seconds": 4,
    "request_id": "R"
  });
  let file = d.0.join("device/measured.0.json");
  let args = [
    "analyze",
    "performance",
    "--view",
    "compare",
    "--candidate",
    file.to_str().unwrap(),
  ];
  d.write("device/measured.0.json", &np.to_string());
  let report = query(&d.0.join("runs.tsv"), &args, 0);
  let same_request = &report["rows"][0];
  assert_eq!(same_request["base_decode"], 1.);
  assert_eq!(same_request["new_decode"], 0.5);
  assert!(same_request["decode_x"].is_null());
  assert!(same_request["reason"]
    .as_str()
    .unwrap()
    .starts_with("unverified"));
  let mut changed = np;
  changed["timing"] = json!("replay");
  d.write("device/measured.0.json", &changed.to_string());
  let report = query(&d.0.join("runs.tsv"), &args, 0);
  assert_eq!(report["rows"][0]["reason"], "different timing");
}

#[test]
fn repository_requires_explicit_queue_when_ambiguous() {
  let d = Scratch::new("ambiguous");
  d.write("Cargo.toml", "");
  d.write("framework/inference/marker", "");
  for q in ["one", "two"] {
    d.write(&format!(".cache/rk1828/{q}/control/jobs"), "a build\n");
    d.write(&format!(".cache/rk1828/{q}/evidence/tasks.tsv"), "");
  }
  let error = query(&d.0, &["manage", "jobs", "--status"], 1);
  assert_eq!(error["incomplete"], true);
  assert!(error["messages"]["errors"][0]
    .as_str()
    .unwrap()
    .contains("Select one source"));
  assert_eq!(
    query(
      &d.0.join(".cache/rk1828/one"),
      &["manage", "jobs", "--status"],
      0
    )["total"],
    1
  );
}

#[test]
fn controller_only_shell_errors() {
  let d = Scratch::new("controller");
  d.write("control/jobs", "a run\n");
  d.write(
    "evidence/tasks.tsv",
    "2026-12-20T12:59:54+08:00\tqueue\tstarted\t123\n",
  );
  d.write(
    "evidence/queue.log",
    "2026-12-20T12:59:54+08:00\tqueue\tstarted\t123\nline 33: bad substitution\n",
  );
  let x = query(&d.0, &["manage", "jobs", "--log", "--errors"], 0);
  assert_eq!(x["rows"][0]["file"], "queue.log");
  assert_eq!(x["rows"][0]["time"], "2026-12-20T12:59:54+08:00");
  assert_eq!(x["rows"][0]["message"], "line 33: bad substitution");
}

#[test]
fn coverage_counts_selected_rows_once() {
  let report = query(&root(), &["analyze", "coverage", "--features"], 0);
  assert_eq!(report["summary"]["records"], 154);
  assert_eq!(report["summary"]["executed"], 150);
  assert_eq!(report["summary"]["scopes"]["diagnostic"], 14);
  assert_eq!(report["summary"]["scopes"]["excluded-capacity"], 4);
  let soc = query(
    &root().join("tests/fixtures/specferry/soc"),
    &["analyze", "coverage"],
    0,
  );
  assert_eq!(soc["summary"]["executed"], 1);
  assert!(soc["rows"][0]["model"].is_null());
}

#[cfg(unix)]
#[test]
fn screening_aliases_do_not_replace_controls_or_change_caps() {
  let dir = Scratch::new("screening");
  dir.write(
    "jobs.tsv",
    concat!(
      "tag\tkind\tcap\tseconds\tids\n",
      "a\tscreen\t6\t10\t1 2\n",
      "b\tscreen\t6\t10\t1  2\n",
      "c\tscreen\t5\t10\t1 2\n",
      "d\trequest\t6\t10\t1 2\n",
      "e\tscreen\t6\t10\t1 2\n",
    ),
  );
  for profile in ["qwen35-9b-w4", "gemma4-e4b-w4", "gemma4-14b-w6"] {
    for mode in ["independent", "compare", "grouped"] {
      let result = query(
        &dir.0.join("jobs.tsv"),
        &["bench", "requests", "--profile", profile, "--mode", mode],
        0,
      );
      let expected = if mode == "grouped" {
        json!([{"ordinal":2,"tag":"b","duplicate_of":"a"}])
      } else {
        json!([])
      };
      assert_eq!(result["summary"]["skipped"], expected);
      assert_eq!(result["summary"]["requests"], 5);
    }
  }
}

#[test]
fn supervised_schedule_preserves_controls_and_rejects_cross_request_leaks() {
  use std::os::unix::fs::PermissionsExt;
  let scratch = Scratch::new("schedule");
  let dir = &scratch.0;
  let table = dir.join("inputs.tsv");
  scratch.write(
    "inputs.tsv",
    concat!(
      "tag\tkind\tcap\tseconds\tids\n",
      "s\tseed\t2\t10\t1\n",
      "a\trequest\t16\t10\t2\n",
      "b\trequest\t6\t10\t3\n",
      "a2\trequest\t16\t10\t2\n",
    ),
  );
  let supervisor = dir.join("mock");
  scratch.write(
    "mock",
    include_str!("../../fixtures/specferry/schedule/supervisor.sh"),
  );
  fs::set_permissions(&supervisor, fs::Permissions::from_mode(0o700)).unwrap();
  let preview = |profile: &str, budget: &str| {
    let result = cargo_bin_cmd!()
      .args([
        "bench",
        "requests",
        "--profile",
        profile,
        "--budget",
        budget,
        "--json",
        "--location",
      ])
      .arg(&table)
      .assert()
      .success();
    serde_json::from_slice::<Value>(&result.get_output().stdout).unwrap()["rows"]
      .as_array()
      .unwrap()
      .len()
  };
  assert_eq!(preview("gemma12-w4", "30"), 4);
  assert_eq!(preview("qwen4-w6", "20"), 3);
  let run = |bad: bool| {
    let result = cargo_bin_cmd!()
      .args([
        "bench",
        "requests",
        "--mode",
        "compare",
        "--profile",
        "qwen4-w6",
        "--location",
      ])
      .arg(&table)
      .args(["--json", "--supervisor"])
      .arg(&supervisor)
      .arg("--output")
      .current_dir(dir)
      .env("CORRUPT", if bad { "1" } else { "" })
      .arg(if bad { "bad" } else { "good" })
      .assert();
    if bad {
      result.failure();
    } else {
      result.success();
    }
  };
  run(false);
  run(true);
  assert!(dir
    .join("good/results/grouped-0005/accepted.json")
    .is_file());
  assert!(dir.join("bad/control/halt").is_file());
  assert!(!dir.join("bad/results/grouped-0005/accepted.json").exists());
  let stats = query(&dir.join("good"), &["analyze", "performance"], 0);
  let totals = &stats["summary"];
  assert_eq!(totals["loads"], 5);
  assert_eq!(totals["requests"], 7);
  assert_eq!(totals["by_arm"]["independent"]["loads"], 3);
  assert_eq!(totals["by_arm"]["grouped"]["loads"], 1);
  assert_eq!(totals["by_arm"]["seed"]["loads"], 1);
  assert_eq!(totals["by_arm"]["grouped"]["setup_s"], 1.);
  assert!(totals["elapsed_s"].as_f64().unwrap() > 0.);
  assert!(totals["turnaround_ratio"].as_f64().unwrap() > 0.);
  let partial = query(&dir.join("bad"), &["analyze", "performance"], 0);
  assert!(partial["summary"]["turnaround_ratio"].is_null());
  let logs = query(
    &dir.join("bad"),
    &["manage", "jobs", "--log", "--name", "grouped-0005"],
    0,
  );
  assert_eq!(logs["summary"]["files"], 3);
  assert!(logs["rows"].as_array().unwrap().iter().any(|row| {
    row["file"] == "failure.txt"
      && row["message"]
        .as_str()
        .unwrap()
        .contains("Isolation mismatch")
  }));
  let logs = query(&dir.join("good"), &["manage", "jobs", "--log"], 0);
  assert_eq!(logs["summary"]["files"], 10);
  assert!(logs["rows"]
    .as_array()
    .unwrap()
    .iter()
    .any(|row| row["file"] == "stdout.log"));
}

#[test]
fn deployment_is_complete_and_never_overwrites() {
  let dir = Scratch::new("deployment");
  let src = dir.0.join("source");
  let dst = dir.0.join("copy");
  let (from, to) = (src.to_str().unwrap(), dst.to_str().unwrap());
  dir.write("source/model/data", "abc");
  dir.write("source/payload.tsv", "3\tmodel/data\n");
  let stage = ["manage", "artifacts", "--stage", from, "--output", to];
  assert_eq!(query(&dir.0, &stage, 0)["summary"]["payload_files"], 1);
  query(&dir.0, &stage, 1);
  dir.write("copy/model/data", "xx");
  query(&dir.0, &["manage", "artifacts", "--verify", to], 1);
  dir.write("source/payload.tsv", "3\t../copy/model/data\n");
  let bad = dir.0.join("bad");
  query(
    &dir.0,
    &[
      "manage",
      "artifacts",
      "--stage",
      from,
      "--output",
      bad.to_str().unwrap(),
    ],
    1,
  );
  assert!(!bad.exists());
}

#[test]
fn artifact_commands_require_an_identified_np101_bundle() -> specferry_inference::Result<()> {
  let dir = Scratch::new("soc-publication");
  let soc = dir.0.join("soc");
  let doc = np101_fixture::fixture(&soc, np101_fixture::MODEL, 1)?;
  let verify = ["manage", "artifacts", "--verify", soc.to_str().unwrap()];
  let stage = |to: &Path, code| {
    query(
      &dir.0,
      &[
        "manage",
        "artifacts",
        "--stage",
        soc.to_str().unwrap(),
        "--output",
        to.to_str().unwrap(),
      ],
      code,
    )
  };
  let count = doc["files"].as_object().unwrap().len();
  assert_eq!(query(&dir.0, &verify, 0)["summary"]["payload_files"], count);
  assert_eq!(
    stage(&dir.0.join("copy"), 0)["summary"]["payload_files"],
    count
  );
  let rejected = || {
    let bad = dir.0.join("bad");
    query(&dir.0, &verify, 1);
    stage(&bad, 1);
    assert!(!bad.exists());
  };
  let manifest = soc.join("bundle.json");
  for family in [None, Some("opt"), Some("unknown")] {
    let mut wrong = doc.clone();
    if let Some(family) = family {
      wrong["model_family"] = json!(family);
    } else {
      wrong.as_object_mut().unwrap().remove("model_family");
    }
    save(&manifest, &wrong)?;
    rejected();
  }
  save(&manifest, &doc)?;
  let request = soc.join("request/request.json");
  let mut changed = specferry_inference::artifacts::read_json(&request)?;
  let original = changed.clone();
  changed["target"] = json!("bad");
  save(&request, &changed)?;
  assert_eq!(
    doc["files"]["request/request.json"]["bytes"],
    request.metadata()?.len()
  );
  rejected();
  save(&request, &original)?;
  query(&dir.0, &verify, 0);
  std::os::unix::fs::symlink(dir.0.join("copy"), soc.join("alias"))?;
  query(&dir.0, &verify, 1);
  Ok(())
}

#[test]
fn tensor_snapshots_check_names_signed_zero_and_late_failures() {
  let dir = Scratch::new("snapshots");
  let left = dir.0.join("left");
  let right = dir.0.join("right");
  for path in [&left, &right] {
    fs::create_dir(path).unwrap();
    fs::write(path.join("kv.f16"), vec![0u8; 65536]).unwrap();
    fs::write(path.join("state.f32"), 1f32.to_le_bytes()).unwrap();
  }
  let compare = |options: &[&str], code| {
    let mut args = vec![
      "analyze",
      "output",
      "--snapshots",
      "--reference",
      left.to_str().unwrap(),
      "--actual",
      right.to_str().unwrap(),
    ];
    args.extend_from_slice(options);
    query(&dir.0, &args, code)
  };
  assert_eq!(
    compare(&["--bitwise"], 0)["summary"]["identical_tensors"],
    2
  );
  let mut zeros = vec![0u8; 65536];
  zeros[1] = 128;
  fs::write(right.join("kv.f16"), zeros).unwrap();
  fs::write(right.join("state.f32"), 2f32.to_le_bytes()).unwrap();
  let diff = compare(&["--atol", "0.01", "--limit", "1"], 1);
  assert_eq!(diff["summary"]["first_difference"], "kv.f16");
  assert_eq!(diff["summary"]["first_failed_tensor"], "state.f32");
  assert_eq!(diff["summary"]["failed_elements"], 1);
  assert_eq!(diff["omitted"], 1);
  assert_eq!(compare(&["--bitwise"], 1)["summary"]["failed_elements"], 2);
  fs::write(right.join("extra.f16"), [0, 0]).unwrap();
  compare(&["--check"], 1);
}

#[test]
fn tensor_acceptance_handles_block_boundary_and_signed_zero() {
  let dir = Scratch::new("tensor-validation");
  let reference = dir.0.join("reference");
  let actual = dir.0.join("actual");
  let run = |args: &[&str], exit| {
    let mut cmd = vec![
      "analyze",
      "output",
      "--check",
      "--reference",
      reference.to_str().unwrap(),
      "--actual",
      actual.to_str().unwrap(),
      "--dtype",
      "f16",
    ];
    cmd.extend_from_slice(args);
    query(&dir.0, &cmd, exit)["summary"].clone()
  };
  let mut data = vec![0u8; 65538];
  fs::write(&reference, &data).unwrap();
  data[65537] = 0x80;
  fs::write(&actual, &data).unwrap();
  assert_eq!(run(&[], 0)["passed"], true);
  assert_eq!(run(&["--bitwise"], 1)["first_failed_index"], 32768);
  data[65537] = 0x3c;
  fs::write(&actual, &data).unwrap();
  assert_eq!(run(&["--atol", "1"], 0)["max_abs_error"], 1.);
  let mut analyze = vec![
    "analyze",
    "output",
    "--reference",
    reference.to_str().unwrap(),
    "--actual",
    actual.to_str().unwrap(),
    "--dtype",
    "f16",
  ];
  let diagnostic = query(&dir.0, &analyze, 0);
  assert_eq!(diagnostic["summary"]["passed"], false);
  assert!(diagnostic["summary"]["relative_l2"].is_null());
  analyze.push("--check");
  assert_eq!(query(&dir.0, &analyze, 1)["summary"]["failed_elements"], 1);
  data[65537] = 0x7e;
  fs::write(&actual, &data).unwrap();
  run(&[], 1);
  fs::write(&actual, [0]).unwrap();
  run(&[], 1);
}

#[test]
fn tensor_batch_orders_results_and_isolates_bad_files_across_snapshots() {
  let tree = Scratch::new("tensor-batch");
  let dir = &tree.0;
  let path = dir.join("pairs.jsonl");
  let mut words = vec![1f32; 16392];
  let write = |name: &str, values: &[f32]| {
    let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(dir.join(name), bytes).unwrap();
  };
  write("expected.bin", &words);
  words[16384] = 1.125;
  words[16391] = 1.25;
  write("actual.bin", &words);
  write("nan", &[f32::NAN]);
  write("short", &[1.]);
  for name in ["a", "b"] {
    fs::create_dir(dir.join(name)).unwrap();
    write(&format!("{name}/hidden.f32"), &[0., 2.]);
    write(&format!("{name}/state.f32"), &[3.]);
  }
  write("b/hidden.f32", &[-0., 2.]);
  let lines = [
    json!({"id":"same","reference":"expected.bin","actual":"expected.bin","dtype":"f32"}),
    json!({"id":"late","reference":"expected.bin","actual":"actual.bin","dtype":"f32",
      "rtol":0.125, "elements":16392}),
    json!({"id":"missing","reference":"absent","actual":"actual.bin","dtype":"f32"}),
    json!({"id":"state","reference":"a","actual":"b","snapshots":true,"bitwise":true}),
    json!({"id":"nan","reference":"nan","actual":"nan","dtype":"f32"}),
    json!({"id":"wrong-size","reference":"expected.bin","actual":"short","dtype":"f32"}),
    json!({"id":"rows","reference":"expected.bin","actual":"actual.bin","dtype":"f32",
      "row_elements":8196,"atol":0.25}),
    json!({"id":"overflow","reference":"short","actual":"short","dtype":"f32",
      "elements":u64::MAX}),
    json!({"id":"same-again","reference":"a","actual":"b","snapshots":true,"atol":0.}),
  ];
  let manifest = lines
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
  fs::write(&path, manifest).unwrap();
  let run = |threads, kernel| {
    query(
      dir,
      &[
        "analyze",
        "output",
        "--batch",
        path.to_str().unwrap(),
        "--threads",
        threads,
        "--kernel",
        kernel,
      ],
      1,
    )
  };
  let scalar = run("1", "scalar");
  let pool = run("4", "auto");
  assert_eq!(scalar["rows"], pool["rows"]);
  assert_eq!(scalar["messages"], pool["messages"]);
  assert_eq!(pool["summary"]["failed"], 6);
  let rows = pool["rows"].as_array().unwrap();
  assert_eq!(rows.len(), lines.len());
  for (row, line) in rows.iter().zip(lines) {
    assert_eq!(row["id"], line["id"]);
  }
  assert_eq!(rows[1]["first_failed_index"], 16391);
  assert_eq!(rows[1]["max_abs_error"], 0.25);
  assert_eq!(rows[1]["failed_elements"], 1);
  assert!(rows[2]["error"].as_str().unwrap().contains("absent"));
  assert_eq!(rows[3]["first_failed_tensor"], "hidden.f32");
  assert_eq!(rows[3]["rows"][0]["first_failed_index"], 0);
  assert_eq!(rows[4]["error"], "Nonfinite difference at element 0");
  assert!(rows[5]["error"].is_string());
  assert_eq!(rows[6]["rows"][1]["max_abs_error"], 0.25);
  assert!(rows[7]["error"].is_string());
  assert_eq!(rows[8]["passed"], true);
  assert_eq!(rows[8]["identical_tensors"], 1);
}

#[test]
fn tensor_batch_requires_unambiguous_inputs_and_preserves_diagnostic_exits() {
  let tree = Scratch::new("tensor-batch-policy");
  tree.write("expected", "A");
  tree.write("actual", "B");
  let input = tree.0.join("pairs.jsonl");
  let run = |args: &[&str], status| {
    let mut command = vec!["analyze", "output", "--batch", input.to_str().unwrap()];
    command.extend_from_slice(args);
    query(&tree.0, &command, status)
  };
  let valid = json!({"id":"q","reference":"expected","actual":"actual","dtype":"u8"});
  fs::write(&input, valid.to_string()).unwrap();
  assert_eq!(run(&[], 0)["rows"][0]["diagnostic"], true);
  assert_eq!(run(&["--check"], 1)["rows"][0]["passed"], false);
  run(&["--threads", "0"], 2);
  run(&["--atol", "100"], 2);
  run(
    &[
      "--reference",
      "expected",
      "--actual",
      "actual",
      "--dtype",
      "u8",
    ],
    2,
  );
  for invalid in [
    String::new(),
    format!("{valid}\n{valid}"),
    json!({"id":"q","reference":"expected","actual":"actual"}).to_string(),
    json!({"id":"q","reference":"expected","actual":"actual","dtype":"u8",
      "bitwise":true,"rtol":0.0})
    .to_string(),
    json!({"id":"q","reference":"a","actual":"b","snapshots":true,"dtype":"f32"}).to_string(),
    json!({"id":"q","reference":"a","actual":"b","dtype":"f32","atoll":0.01}).to_string(),
  ] {
    fs::write(&input, invalid).unwrap();
    assert_eq!(run(&[], 1)["total"], 0);
  }
  // The exact tolerance is one binary64 step above a rounded decimal significand / 1e16.
  let boundary = 0.9007199254740993f64;
  fs::write(tree.0.join("expected"), 0f64.to_le_bytes()).unwrap();
  fs::write(tree.0.join("actual"), boundary.to_le_bytes()).unwrap();
  let pair = json!({"id":"exact","reference":"expected","actual":"actual","dtype":"f64",
    "atol":boundary});
  fs::write(&input, pair.to_string()).unwrap();
  assert_eq!(run(&[], 0)["rows"][0]["max_abs_error"], boundary);
}

#[test]
fn discover_offline_without_checkout() {
  let outside = tempfile::tempdir().unwrap();
  let invoke = |args: &[&str]| {
    let result = cargo_bin_cmd!()
      .current_dir(outside.path())
      .args(args)
      .assert()
      .success();
    String::from_utf8(result.get_output().stdout.clone()).unwrap()
  };
  let page = invoke(&[]);
  assert!(page.contains("np101-ep") && page.contains("np101-soc"));
  assert!(page.contains("bench model") && page.contains("--dry-run"));
  assert!(!page.contains('\x1b'));
  assert!(invoke(&["help", "--compact"]).contains("omitted=0 "));
  assert!(invoke(&["help", "--format", "man"]).contains(".SH \"specferry analyze parity\""));
  let profiles = invoke(&["help", "profiles", "--target", "rk1828", "--json"]);
  let report: Value = serde_json::from_str(&profiles).unwrap();
  assert!(report["rows"]
    .as_array()
    .unwrap()
    .iter()
    .any(|r| r["name"] == "gemma12-w4"));
}

#[path = "specferry_workflow.rs"]
mod workflow;

#[path = "specferry_evidence.rs"]
mod evidence;
