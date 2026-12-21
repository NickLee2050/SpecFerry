use serde_json::{json, Value};
use specferry::common::{locate, Options, Report};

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

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .into()
}

fn query(path: &Path, args: &[&str], exit: i32) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_specferry"))
        .args(args)
        .arg("--location")
        .arg(path)
        .arg("--json")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(exit), "{:?}", output);
    if output.stdout.is_empty() {
        assert_ne!(exit, 0);
        return Value::Null;
    }
    serde_json::from_slice(&output.stdout).unwrap()
}

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("specferry test {name} {}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, data: &str) {
        let file = self.0.join(name);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, data).unwrap();
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn cli_usage_and_discovery() {
    for args in [
        vec!["results", "--limit", "0"],
        vec!["status", "--json", "--verbose"],
        vec!["compare", "--backend", "session"],
        vec!["compare", "--precision", "w6,W6A16"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_specferry"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
    let output = Command::new(env!("CARGO_BIN_EXE_specferry"))
        .current_dir(root().join("docs"))
        .args(["results", "--model", "missing", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["total"], 0);
    assert!(query(&root().join("unknown"), &["results"], 1).is_null());
}

#[test]
fn published_ledger() {
    let report = query(&root(), &["results", "--limit", "1"], 0);
    assert_eq!(report["total"], 154);
    assert_eq!(
        report["summary"]["scopes"],
        json!({"repeated":45,"single":91,"diagnostic":14,"excluded-capacity":4})
    );
    let report = query(
        &root(),
        &[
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
    assert!((short["ttft_x"].as_f64().unwrap() - 53.732).abs() < 0.001);
    assert!((short["decode_x"].as_f64().unwrap() - 7.784).abs() < 0.001);
    let long = rows.iter().find(|r| r["input"] == 896).unwrap();
    assert!(long["decode_x"].is_null());
    assert!(long["reason"].is_string());
}

#[test]
fn real_np101_timings() {
    for (mode, n, ttft, decode) in [
        ("soc", 64, 39.00670531, 0.9073105339550418),
        ("ep", 16, 6.971383371, 2.2719253749796136),
    ] {
        let path = root().join("tests/fixtures/specferry").join(mode);
        let report = query(&path, &["results", "--platform", "np101"], 0);
        let row = &report["rows"][0];
        assert_eq!(row["backend"], mode);
        assert_eq!(row["output"], n);
        assert_eq!(row["ttft_s"], ttft);
        assert!((row["decode_tok_s"].as_f64().unwrap() - decode).abs() < 1e-6);
    }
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
    let x = query(&d.0, &["results"], 1);
    assert_eq!(x["incomplete"], true);
    assert_eq!(x["total"], 1);
    assert_eq!(x["rows"][0]["output_tok_s"], 1.0);
    assert!(x["rows"][0]["decode_tok_s"].is_null());
}

#[test]
fn no_implicit_request_identity() {
    let d = Scratch::new("paired");
    let head="model\tbackend\tdecoder\tinput\tcapacity\tcap\toutput\tstop\truns\tscope\tttft_s\twall_s\toutput_tok_s\tdecode_tok_s\tsource\trequest_id\n";
    let row = "M\tB\tw4\t3\t64\t2\t2\teos\t1\tsingle\t1\t2\t1\t1\tS\t";
    let args = ["compare", "--precision", "w4,w6"];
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
    assert_eq!(query(&file, &args, 0)["rows"][0]["ttft_x"], 1.0);
    d.write(
        "pair.tsv",
        &format!(
            "{head}{row}A\n{}A\n",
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
    let report = query(&d.0, &["status"], 0);
    assert_eq!(report["warnings"], 1);
    assert_eq!(report["summary"]["controller"], "held");
    assert_eq!(report["summary"]["counts"], json!({"done":1,"deferred":1}));
    assert!(report["summary"]["eta"].is_null());
    let missing = query(&d.0, &["logs", "--job", "b"], 1);
    assert_eq!(missing["incomplete"], true);
}

#[test]
fn recovery_is_independent_of_success() {
    let d = Scratch::new("health");
    d.write("result.json", r#"{"clean":true}"#);
    assert_eq!(
        query(&d.0, &["status"], 0)["summary"]["recovery"],
        "unknown"
    );
    d.write("np101-recovery-required.json", r#"{"reason":"test"}"#);
    d.write("preflight.json", r#"{"passed":true}"#);
    d.write("incident.json", r#"{"reason":"fault"}"#);
    d.write("health.json", r#"{"clean":false}"#);
    let report = query(&d.0.join("result.json"), &["status"], 0);
    assert_eq!(report["total"], 5);
    assert_eq!(report["summary"]["recovery"], "required");
    d.write("np101-recovery-required.json", "{");
    assert_eq!(
        query(&d.0, &["status"], 1)["summary"]["recovery"],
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
    let report = query(&d.0, &["logs", "--errors", "--tail", "3"], 0);
    assert_eq!(report["total"], 1);
    assert_eq!(report["rows"][0]["count"], 2);
    assert_eq!(report["rows"][0]["last_time"], "2026-12-20T00:01:00Z");
    assert!(report["rows"][0]["byte"].as_u64().unwrap() > 65536);
    assert_eq!(query(&d.0, &["logs", "--tail", "2"], 0)["total"], 2);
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
    std::os::unix::fs::symlink(d.0.join("outside.log"), d.0.join("queue/evidence/job.log"))
        .unwrap();
    assert_eq!(query(&d.0.join("queue"), &["logs"], 1)["total"], 0);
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
        query(&d.0, &["status"], 0)["summary"]["eta"]["remaining_s"],
        10.0
    );
    d.write("control/jobs", "a run\nb run\nc run\nd build\n");
    assert!(query(&d.0, &["status"], 0)["summary"]["eta"].is_null());
}

#[test]
fn cross_platform_requires_same_request_and_timing() {
    let d = Scratch::new("cross");
    d.write("runs.tsv",concat!("model\tbackend\tdecoder\tinput\tcapacity\tcap\toutput\tstop\truns\tscope\tttft_s\twall_s\toutput_tok_s\tdecode_tok_s\tsource\trequest_id\n",
        "M\tSpecFerry\tW6A16\t3\t64\t2\t2\teos\t1\tsingle\t1\t2\t1\t1\tS\tR\n"));
    let np = json!({"model":"M","decoder":"W6A16","input_tokens":3,"capacity":64,
        "max_new_tokens":2,"generated_tokens":2,"stop_reason":"eos","first_token_seconds":2,
        "total_seconds":4,"request_id":"R"});
    let file = d.0.join("device/measured.0.json");
    let args = ["compare", "--candidate", file.to_str().unwrap()];
    d.write("device/measured.0.json", &np.to_string());
    let report = query(&d.0.join("runs.tsv"), &args, 0);
    assert_eq!(report["rows"][0]["decode_x"], 0.5);
    let mut changed = np;
    changed["timing"] = json!("replay");
    d.write("device/measured.0.json", &changed.to_string());
    let report = query(&d.0.join("runs.tsv"), &args, 0);
    assert_eq!(report["rows"][0]["reason"], "different timing");
}

#[test]
fn repository_requires_explicit_queue_when_ambiguous() {
    let d = Scratch::new("ambiguous");
    d.write("CMakeLists.txt", "");
    d.write("tools/benchmark/marker", "");
    for q in ["one", "two"] {
        d.write(&format!(".cache/rk1828/{q}/control/jobs"), "a build\n");
        d.write(&format!(".cache/rk1828/{q}/evidence/tasks.tsv"), "");
    }
    assert!(query(&d.0, &["status"], 1).is_null());
    assert_eq!(
        query(&d.0.join(".cache/rk1828/one"), &["status"], 0)["total"],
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
    let x = query(&d.0, &["logs", "--errors"], 0);
    assert_eq!(x["rows"][0]["file"], "queue.log");
    assert_eq!(x["rows"][0]["time"], "2026-12-20T12:59:54+08:00");
    assert_eq!(x["rows"][0]["message"], "line 33: bad substitution");
}

#[test]
fn coverage_counts_selected_rows_once() {
    let report = query(&root(), &["coverage", "--features"], 0);
    assert_eq!(report["summary"]["records"], 154);
    assert_eq!(report["summary"]["executed"], 150);
    assert_eq!(report["summary"]["scopes"]["diagnostic"], 14);
    assert_eq!(report["summary"]["scopes"]["excluded-capacity"], 4);
    let soc = query(
        &root().join("tests/fixtures/specferry/soc"),
        &["coverage"],
        0,
    );
    assert_eq!(soc["summary"]["executed"], 1);
    assert!(soc["rows"][0]["model"].is_null());
}

#[cfg(unix)]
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
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_specferry"));
    cmd.args([
        "bench",
        "schedule",
        "--mode",
        "compare",
        "--profile",
        "qwen4-w6",
        "--location",
    ])
    .arg(&table)
    .arg("--json");
    let preview = |profile: &str, budget: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_specferry"))
            .args([
                "bench",
                "schedule",
                "--profile",
                profile,
                "--budget",
                budget,
                "--json",
                "--location",
            ])
            .arg(&table)
            .output()
            .unwrap();
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["rows"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!(preview("gemma12-w4", "30"), 4);
    assert_eq!(preview("qwen4-w6", "20"), 3);
    cmd.arg("--supervisor")
        .arg(&supervisor)
        .arg("--output")
        .current_dir(dir);
    let run = |bad: bool| {
        let output = Command::new(cmd.get_program())
            .args(cmd.get_args())
            .current_dir(dir)
            .env("CORRUPT", if bad { "1" } else { "" })
            .arg(if bad { "bad" } else { "good" })
            .output()
            .unwrap();
        assert_ne!(
            output.status.success(),
            bad,
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    run(false);
    run(true);
    assert!(dir
        .join("good/results/grouped-0005/accepted.json")
        .is_file());
    assert!(dir.join("bad/control/halt").is_file());
    assert!(!dir.join("bad/results/grouped-0005/accepted.json").exists());
}
