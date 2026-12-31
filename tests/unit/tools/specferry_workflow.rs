use super::{query, Scratch};
use serde_json::json;
use std::fs;

fn workspace(name: &str) -> Scratch {
  let tree = Scratch::new(name);
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  tree
}

#[test]
fn workflow_help_and_multi_target_preview() {
  let tree = workspace("workflow-matrix");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let list = run(&["help", "commands"], 0);
  let commands: Vec<_> = list["rows"]
    .as_array()
    .unwrap()
    .iter()
    .map(|r| r["name"].as_str().unwrap())
    .collect();
  assert_eq!(commands, ["compile", "bench", "analyze", "manage", "help"]);
  assert_eq!(list["rows"][0]["access"], "local or remote build");
  assert_eq!(list["rows"][1]["access"], "device optional");
  let mut args = vec![
    "compile",
    "model",
    "--name",
    "qwen4-9b-a3b",
    "--layers",
    "0-3",
    "--target",
    "rk1828,np101-soc",
    "--target",
    "rk1828",
    "--cores",
    "1,2",
    "--tokens-per-pass",
    "4,128",
    "--dry-run",
  ];
  assert_eq!(run(&args, 0)["total"], 8);
  args.extend(["--shape-mode", "dynamic"]);
  let dynamic = run(&args, 0);
  assert_eq!(dynamic["total"], 4);
  assert_eq!(dynamic["rows"][2]["target"], "np101-soc");
  assert_eq!(dynamic["rows"][0]["tokens_per_pass"], json!([4, 128]));
  args.extend(["--device", "0"]);
  run(&args, 1);
  run(
    &[
      "bench",
      "model",
      "--name",
      "qwen4-9b-a3b",
      "--target",
      "rk1828,",
      "--dry-run",
    ],
    1,
  );
  run(
    &[
      "bench",
      "program",
      "--name",
      "cli",
      "--target",
      "unknown",
      "--dry-run",
    ],
    1,
  );
  assert!(!tree.0.join(".cache").exists());
}

#[test]
fn workflow_settings_and_catalog() {
  let tree = workspace("workflow-config");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  tree.write(
    ".specferry/local.toml",
    "[workflow]\ntargets=['rk1828']\nprecision='w8a16'",
  );
  tree.write(
    ".specferry/catalog.toml",
    r#"
[models.small]
family = "unit"
variant = "dense"
layers = 2
aliases = ["sample"]
[targets.mock]
adapter = "host"
"#,
  );
  let file = tree.0.join("sample.toml");
  let targets = run(&["help", "targets"], 0);
  assert!(targets["rows"]
    .as_array()
    .unwrap()
    .iter()
    .any(|item| item["name"] == "mock"));
  tree.write(
    "sample.toml",
    "targets=['mock','rk1828']\n[target-options.rk1828]\nprecision='w4a16'",
  );
  let mut args = vec![
    "compile",
    "model",
    "--name",
    "sample",
    "--plan",
    file.to_str().unwrap(),
    "--dry-run",
  ];
  let r = run(&args, 0);
  assert_eq!(r["rows"][0]["name"], "small");
  assert_eq!(r["rows"][1]["precision"], "w4a16");
  args.extend(["--with-precision", "w6a16"]);
  assert_eq!(run(&args, 0)["rows"][1]["precision"], "w6a16");
  args.extend(["--precision", "w4a16"]);
  run(&args, 2);
  let init = ["manage", "env", "--init"];
  run(&init, 0);
  assert_eq!(run(&init, 0)["summary"]["updated"], false);
  assert_eq!(
    run(&["manage", "env", "--show"], 0)["rows"][0]["status"],
    "recorded"
  );
}

#[test]
fn retired_models_stay_unavailable_with_an_older_project_catalog() {
  let tree = workspace("retired-models");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let targets = "np101-ep,np101-soc,rk1828";
  let check = || {
    let models = run(&["manage", "models"], 0);
    let rows = models["rows"].as_array().unwrap();
    for id in [
      "opt-350m",
      "gemma4-8b-a4b",
      "qwen4-5b-dense",
      "qwen3.5-9b-a2.6b",
    ] {
      let row = rows.iter().find(|row| row["name"] == id).unwrap();
      assert_eq!(row["status"], "retired", "{id}");
    }
    let plan = run(
      &[
        "compile",
        "model",
        "--name",
        "opt-350m",
        "--target",
        targets,
        "--dry-run",
      ],
      0,
    );
    assert_eq!(plan["total"], 3);
    assert_eq!(plan["summary"]["eligible"], 0);
    for row in plan["rows"].as_array().unwrap() {
      assert!(row["reason"]
        .as_str()
        .unwrap()
        .contains("retired models entry: opt-350m"));
    }
  };
  check();
  tree.write(
    "config/catalog.toml",
    r#"
[targets.np101-ep]
adapter = "np101-ep"
[targets.np101-soc]
adapter = "np101-soc"
[targets.rk1828]
adapter = "rk1828"
[models.opt-350m]
retired-targets = ["rk1828"]
aliases = ["older-opt"]
[models.gemma4-8b-a4b]
status = "active"
[models.qwen4-5b-dense]
status = "experimental"
"#,
  );
  tree.write(
    ".specferry/catalog.toml",
    "[models.local]\nretired-targets = ['np101-ep']",
  );
  tree.write(".specferry/retired.toml", "entries = ['models/opt-350m']");
  let restored = run(&["manage", "models", "--name", "older-opt", "--restore"], 0);
  assert_eq!(restored["summary"]["updated"], true);
  check();
  let local = run(
    &["manage", "models", "--name", "local", "--target", targets],
    0,
  );
  assert_eq!(local["rows"][0]["status"], "retired");
  assert_eq!(local["rows"][1]["status"], "active");
  tree.write(
    ".specferry/catalog.toml",
    "[models.opt-350m]\nstatus='active'",
  );
  run(&["manage", "models"], 1);
  tree.write(".specferry/catalog.toml", "[models.OPT-350M]");
  run(&["manage", "models"], 1);
}

#[test]
fn durable_dispatch_with_dependencies_and_replay() {
  let tree = workspace("workflow-queue");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let job = |name: &str, extra: &[&str]| {
    let mut args = vec![
      "bench",
      "operator",
      "--name",
      "gemm",
      "--target",
      "native",
      "--enqueue",
      "--queue",
      "tests",
      "--job-name",
      name,
    ];
    args.extend(extra);
    run(&args, 0)
  };
  let a = job("first", &["--request-id", "once"]);
  assert_eq!(a, job("first", &["--request-id", "once"]));
  job("needs-first", &["--depends-on", "first"]);
  job("independent", &[]);
  run(
    &["manage", "jobs", "--name", "independent", "--move-to", "1"],
    0,
  );
  let queues = run(&["manage", "queues", "--name", "tests", "--pause"], 0);
  assert_eq!(
    queues["rows"][0]["order"],
    json!(["independent", "first", "needs-first"])
  );
  run(
    &[
      "manage",
      "jobs",
      "--name",
      "first",
      "--cancel",
      "--if-version",
      "0",
    ],
    1,
  );
  run(&["manage", "jobs", "--name", "first", "--cancel"], 0);
  run(&["manage", "queues", "--run"], 0);
  run(&["manage", "queues", "--name", "tests", "--resume"], 0);
  run(&["manage", "queues", "--run"], 0);
  fs::remove_file(tree.0.join(".cache/specferry/scheduler/state.json")).unwrap();
  let jobs = run(&["manage", "jobs"], 0);
  assert_eq!(jobs["rows"][1]["state"], "skipped");
  assert_eq!(jobs["rows"][2]["state"], "done");
  let perf = run(&["analyze", "performance", "--job", "independent"], 0);
  assert_eq!(perf["summary"]["scope"], "cpu-control");
  let file = std::path::Path::new(jobs["rows"][2]["location"].as_str().unwrap())
    .join("independent.experiment.json");
  let paths = run(&["manage", "queues", "--name", "tests", "--paths"], 0);
  assert!(paths["rows"][0]["directory"].is_null());
  let independent = &paths["rows"][2];
  assert_eq!(independent["directory"], jobs["rows"][2]["location"]);
  assert_eq!(independent["log"], json!(file.with_file_name("run.log")));
  assert_eq!(
    independent["reports"],
    json!([file.with_file_name("report.json"), file])
  );
  run(&["manage", "queues", "--name", "tests", "--log"], 1);
  let native = query(&file, &["analyze", "performance"], 0);
  assert_eq!(native["rows"][0]["wall_s"], perf["summary"]["wall_s"]);
  assert_eq!(native["rows"][0]["numerics"], "passed");
  run(&["analyze", "compilation", "--job", "independent"], 1);
  run(&["manage", "jobs", "--name", "independent", "--log"], 0);
  run(&["manage", "jobs", "--name", "independent", "--cancel"], 1);
}

#[test]
fn recover_ready_consumers_once_without_starting_a_worker() {
  let tree = workspace("workflow-repair");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let recover = ["manage", "queues", "--name", "test", "--recover"];
  for (job, deps) in [("first", vec![]), ("second", vec!["--depends-on", "first"])] {
    let mut args = vec![
      "bench",
      "operator",
      "--name",
      "gemm",
      "--target",
      "native",
      "--enqueue",
      "--in-queue",
      "test",
      "--job-name",
      job,
    ];
    args.extend(deps);
    run(&args, 0);
  }
  let retired = ".specferry/retired.toml";
  tree.write(retired, "entries=['targets/native']\n");
  let start = ["manage", "queues", "--run", "--compile-slots", "2"];
  run(&start, 0);
  assert_eq!(run(&recover, 0)["summary"]["recovered"], json!([]));
  tree.write(retired, "entries=[]\n");
  run(&["manage", "jobs", "--name", "first", "--retry"], 0);
  run(&start, 0);
  assert_eq!(run(&recover, 0)["rows"][0]["order"], json!(["second"]));
  assert_eq!(run(&recover, 0)["summary"]["recovered"], json!([]));
  run(&start, 0);
  let jobs = run(&["manage", "jobs"], 0);
  assert_eq!(jobs["rows"][0]["attempt"], 2);
  assert_eq!(jobs["rows"][1]["attempt"], 1);
  assert_eq!(jobs["rows"][1]["state"], "done");
}

#[test]
fn archived_partial_run_keeps_distinct_evidence() {
  let tree = Scratch::new("workflow-history");
  tree.write("control/halt", "missing input");
  tree.write("evidence/plan", "test");
  tree.write("evidence/test.ready", "");
  tree.write("evidence/test.metrics", "prefix_ms=10 decode15_ms=300");
  tree.write(
    "evidence/accuracy",
    "candidate-vs-reference 0 16 0.1 0.99 0.12",
  );
  tree.write("evidence/test.budget", "{ loads: [ 2, 3 ], maxCmd: 12 }");
  let run = |args: &[&str]| query(&tree.0, args, 0);
  let j = run(&["manage", "jobs"]);
  assert_eq!(j["summary"]["halt"], true);
  assert_eq!(j["rows"][0]["release"], "unknown");
  tree.write("qualify/results/bad/status", "1");
  tree.write("qualify/results/bad/halt", "");
  tree.write("qualify/results/bad/stdout.log", "missing file");
  tree.write("qualify/results/bad/release", "");
  let job = run(&["manage", "jobs", "--name", "bad"]);
  assert_eq!(job["rows"][0]["failure"], true);
  assert_eq!(job["rows"][0]["reason"], "missing file");
  assert_eq!(job["rows"][0]["release"], "recorded");
  assert_eq!(
    run(&["analyze", "performance"])["rows"][0]["scope"],
    "replay"
  );
  assert_eq!(run(&["analyze", "output"])["rows"][0]["relative_l2"], 0.1);
  assert_eq!(
    run(&["analyze", "compilation"])["rows"][0]["peak_core_mib"],
    3.
  );
}

fn deployment_fixture(name: &str) -> Scratch {
  let tree = workspace(name);
  tree.write(
    ".specferry/catalog.toml",
    r#"
[artifacts.fixture]
name = "qwen4-9b-a3b"
target = "rk1828"
profile = "qwen4-w6"
deployment = "fixture"
files = ["positions.tsv"]
[artifacts.fixture.settings]
backend = "specferry"
precision = "w6a16"
context-capacity = 512
devices = ["a","b","c","d"]
[artifacts.ep]
target = "np101-ep"
name = "qwen3.5-0.8b"
deployment = "local"
[artifacts.ep.settings]
backend = "specferry"
[artifacts.unstaged]
target = "np101-soc"
name = "qwen3.5-0.8b"
[workloads.case]
requests = "inputs.tsv"
"#,
  );
  tree.write(
    "inputs.tsv",
    "tag\tkind\tcap\tseconds\tids\nx\trequest\t2\t10\t1\n",
  );
  tree
}

#[test]
fn deployed_artifacts_use_bench_checks_without_a_queue() {
  let tree = deployment_fixture("deployment-preview");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let mut args = vec!["manage", "artifacts", "--deployed"];
  let all = run(&args, 0);
  assert_eq!(all["total"], 2);
  assert_eq!(all["summary"]["blocked"], 2);
  let ep = run(
    &[
      "manage",
      "artifacts",
      "--deployed",
      "--target",
      "np101-ep",
      "--fields",
      "target,loads",
    ],
    0,
  );
  assert_eq!(ep["rows"], json!([{"target":"np101-ep","loads":null}]));
  args.extend(["--target", "rk1828", "--of-model", "qwen4-9b"]);
  assert!(run(&args, 0)["rows"][0]["reason"]
    .as_str()
    .unwrap()
    .contains("supervisors"));
  tree.write(
    ".specferry/local.toml",
    "[supervisors]\nfixture='/bin/false'\n",
  );
  let missing = run(&args, 0);
  assert_eq!(missing["total"], 1);
  assert!(missing["rows"][0]["reason"]
    .as_str()
    .unwrap()
    .contains("positions.tsv"));
  tree.write("positions.tsv", "0");
  assert_eq!(run(&args, 0)["rows"][0]["reason"], "Select --workload");
  args.extend(["--workload", "case"]);
  let eligible = run(&args, 0);
  let preview = run(
    &[
      "bench",
      "model",
      "--artifact",
      "fixture",
      "--workload",
      "case",
      "--dry-run",
    ],
    0,
  );
  assert_eq!(eligible["summary"]["eligible"], 1);
  assert_eq!(eligible["summary"]["verified_now"], false);
  for field in ["state", "loads", "requests", "devices", "context_capacity"] {
    assert_eq!(eligible["rows"][0][field], preview["rows"][0][field]);
  }
  args.extend(["--verify", "fixture"]);
  run(&args, 1);
  assert!(!tree.0.join(".cache").exists());
}

#[test]
fn supervised_queue_separates_bad_values_from_release_failures() {
  use std::os::unix::fs::PermissionsExt;
  let tree = deployment_fixture("workflow-monitor");
  tree.write(".specferry/local.toml", "[supervisors]\nfixture='mock'\n");
  let supervisor = concat!(
    include_str!("../../fixtures/specferry/schedule/supervisor.sh"),
    r#"
case "$(cat "$4")" in
  3) exit 0 ;;
  2) echo all-zero > numerical-invalid ;;
esac
"#,
    include_str!("../../fixtures/specferry/schedule/monitor.sh")
  );
  tree.write("mock", supervisor);
  fs::set_permissions(tree.0.join("mock"), fs::Permissions::from_mode(0o700)).unwrap();
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let bench = [
    "bench",
    "model",
    "--artifact",
    "fixture",
    "--workload",
    "case",
    "--enqueue",
  ];
  let failed = run(&bench, 1);
  assert!(failed["rows"][0]["reason"]
    .as_str()
    .unwrap()
    .contains("positions.tsv"));
  tree.write("positions.tsv", "0");
  for input in [2, 1, 3, 1] {
    tree.write(
      "inputs.tsv",
      &format!("tag\tkind\tcap\tseconds\tids\nx\trequest\t2\t10\t{input}\n"),
    );
    assert_eq!(run(&bench, 0)["total"], 1);
  }
  run(&["manage", "queues", "--run"], 0);
  let jobs = run(&["manage", "jobs"], 0);
  let states: Vec<_> = jobs["rows"]
    .as_array()
    .unwrap()
    .iter()
    .map(|r| r["state"].as_str().unwrap())
    .collect();
  assert_eq!(
    states,
    ["invalid", "done", "safety-stop", "blocked"],
    "{jobs}"
  );
  let key = jobs["rows"][1]["job"].as_str().unwrap();
  let data = run(&["analyze", "output", "--job", key], 0);
  assert_eq!(data["rows"][0]["result"]["ids"], json!([1, 9]));
  run(&["manage", "queues", "--name", "bench", "--resume"], 0);
  assert!(run(&["manage", "queues"], 0)["summary"]["safety_stop"].is_string());
}

#[test]
fn concurrent_submission_and_retirement_preserve_history() {
  let tree = workspace("workflow-writers");
  std::thread::scope(|scope| {
    for i in 0..4 {
      let root = &tree.0;
      scope.spawn(move || {
        query(
          root,
          &[
            "bench",
            "operator",
            "--name",
            "gemm",
            "--target",
            "native",
            "--enqueue",
            "--job-name",
            &format!("trial-{i}"),
          ],
          0,
        );
      });
    }
  });
  let queues = query(&tree.0, &["manage", "queues"], 0);
  assert_eq!(queues["rows"][0]["pending"], 4);
  query(
    &tree.0,
    &["manage", "env", "--target", "native", "--retire"],
    0,
  );
  query(&tree.0, &["manage", "queues", "--run"], 0);
  let jobs = query(&tree.0, &["manage", "jobs", "--failed"], 0);
  assert_eq!(jobs["total"], 4);
  for row in jobs["rows"].as_array().unwrap() {
    assert!(row["reason"].as_str().unwrap().contains("retired"));
  }
  let retry = ["manage", "jobs", "--name", "trial-0", "--retry"];
  query(&tree.0, &retry, 1);
  query(
    &tree.0,
    &["manage", "env", "--target", "native", "--restore"],
    0,
  );
  query(&tree.0, &retry, 0);
  let select = [
    "manage", "models", "--name", "qwen4-9b", "--target", "rk1828",
  ];
  query(&tree.0, &[&select[..], &["--retire"]].concat(), 0);
  assert_eq!(query(&tree.0, &select, 0)["rows"][0]["status"], "retired");
  query(&tree.0, &[&select[..], &["--restore"]].concat(), 0);
  assert_eq!(query(&tree.0, &select, 0)["rows"][0]["status"], "active");
}

#[test]
fn joint_schedule_checks_pair_and_provenance_before_reporting_ratios() {
  let tree = workspace("joint-schedule");
  let base = ".cache/rk1828/run-001";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  write("evidence/plan", "short\n");
  write("evidence/short.valid", "ok");
  write(
    "control/paired.tsv",
    "specferry-gemma4-e4b-c2048-w4a16-v1 packed-m1\n",
  );
  write("qualify/results/short/pass", "ok");
  write("qualify/results/short/status", "0");
  let path = tree.0.join(base).join("control/paired.tsv");
  let cmd = format!(
    "gemma /test/m1 - /test/m128 --history-policy joint-compare --greedy --paired-placement '{}'",
    path.display()
  );
  write("qualify/results/short/command", &cmd);
  let mut raw = String::from(
    "resident=90 executed=42 early=false\nprecision=W4A16 capacity=2048 packed=true\n\
     audit=reuse m1_tail=1\nids 1\narithmetic_42=true\n\
     audit=joint m1_tail=1\nids 1\narithmetic_42=true\nreuse_joint_equal=true\n",
  );
  let mut table = String::from(
    "input schedule m32 m64 m128 c512 c1024 c2048 history_bytes \
     ttft_s wall_s second_s decode_tps reference_ids\n",
  );
  for (arm, m, k, bytes, first, wall) in [("reuse", 0, 1, 20, 2, 3), ("joint", 1, 0, 10, 1, 2)] {
    raw.push_str(&format!(
      "trial=0 schedule={arm} m1_tail=1\nc512_blocks=1 c1024_blocks=0 c2048_blocks=0\n\
       m32_blocks={m} m64_blocks=0 m128_blocks={k}\nhistory_bytes={bytes}\n\
       wide_blocks=1 wide_rows=32 single_rows=0 decode_rows=1 incremental_calls=42\n\
       wide=true repeat=1 input_tokens=32 output_tokens=2 reset_s=0 ttft_s={first} \
       wall_s={wall} first_decode_s=1 output_tok_s=1 post_first_tok_s=1 stop_reason=eos\n\
       ids 10 106\n"
    ));
    table.push_str(&format!(
      "32 {arm} {m} 0 {k} 1 0 0 {bytes} {first} {wall} 1 1 match\n"
    ));
  }
  raw.push_str("e4b_validation=passed\n");
  write("evidence/short.metrics", &raw);
  write("evidence/short.tsv", &table.replace(' ', "\t"));
  query(
    &tree.0,
    &["manage", "queues", "--name", "paired", "--observe", base],
    0,
  );
  let run = || {
    query(
      &tree.0,
      &["analyze", "performance", "--in-queue", "paired"],
      0,
    )["rows"]
      .clone()
  };
  assert!(run()[1]["ttft_x"].is_null());
  write("qualify/results/short/release", "ok");
  let rows = run();
  assert_eq!(rows.as_array().unwrap().len(), 2);
  assert_eq!(rows[1]["ttft_x"], 2.0);
  assert_eq!(rows[1]["wall_x"], 1.5);
  assert_eq!(rows[1]["kv_saved_pct"], 50.0);
  // Each schedule needs its own numerical evidence, even when the IDs match.
  write(
    "evidence/short.metrics",
    &raw.replacen("arithmetic_42=true\n", "", 1),
  );
  assert!(run()[1]["ttft_x"].is_null());
  write("evidence/short.metrics", &raw);
  write("qualify/results/short/command", &format!("{cmd} --hybrid"));
  assert!(run()[1]["ttft_x"].is_null());
  write("qualify/results/short/command", &cmd);
  write(
    "evidence/short.metrics",
    &raw.replacen("ids 10", "ids 11", 1),
  );
  assert!(run()[1]["ttft_x"].is_null());
}

#[test]
fn queue_paths_and_controller_logs_are_scoped_and_read_only() {
  let tree = workspace("queue-paths");
  let base = ".cache/rk1828/run-001";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  write("evidence/plan", "short\nlong\n");
  write(
    "evidence/controller.log",
    "old error\nfailed=0 error: failed\ncompleted failed=0\n",
  );
  write("qualify/results/short/stdout.log", "trial\n");
  write("evidence/short.metrics", "time_s=1\n");
  write("evidence/short.tsv", "a\tb\n");
  tree.write(".cache/reports/test/run", ".cache/rk1828/older\n");
  let run = |flags: &[&str], code| {
    let mut args = vec!["manage", "queues", "--name", "test"];
    args.extend_from_slice(flags);
    query(&tree.0, &args, code)
  };
  run(&["--observe", base], 0);
  let before = run(&[], 0);
  let paths = run(&["--paths"], 0);
  let rows = &paths["rows"];
  assert!(paths["summary"]["report_dir"].is_null());
  let dir = tree.0.join(base);
  assert_eq!(rows[0]["directory"], json!(dir));
  assert_eq!(rows[0]["log"], json!(dir.join("evidence/controller.log")));
  assert_eq!(
    rows[1]["log"],
    json!(dir.join("qualify/results/short/stdout.log"))
  );
  assert_eq!(
    rows[1]["reports"],
    json!([
      dir.join("evidence/short.metrics"),
      dir.join("evidence/short.tsv")
    ])
  );
  assert!(rows[2]["directory"].is_null());
  assert_eq!(rows[2]["reports"], json!([]));
  tree.write(".cache/reports/test/run", base);
  let linked = run(&["--paths"], 0);
  assert_eq!(
    linked["summary"]["report_dir"],
    json!(tree.0.join(".cache/reports/test"))
  );
  let logs = run(&["--log", "--errors", "--tail", "2"], 0);
  assert_eq!(logs["total"], 1);
  assert_eq!(logs["rows"][0]["message"], "failed=0 error: failed");
  run(&["--paths", "--pause"], 2);
  run(&["--log", "--resume"], 2);
  run(&["--paths", "--type", "compile"], 1);
  assert_eq!(before, run(&[], 0));
  let controller = dir.join("evidence/controller.log");
  fs::remove_file(&controller).unwrap();
  std::os::unix::fs::symlink(tree.0.join("Cargo.toml"), controller).unwrap();
  run(&["--log"], 1);
  assert!(run(&["--paths"], 0)["rows"][0]["log"].is_null());
}

#[test]
fn observed_queue_counts_only_its_plan_and_never_dispatches() {
  let tree = workspace("observed");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let base = ".cache/rk1828/sample";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  write("evidence/plan", "good\nbad\nchain\n");
  write("evidence/started", "1");
  write("evidence/board.log", "2026-01-01T10:10:10 after-good\n");
  for name in ["good", "after-good"] {
    for flag in ["release", "pass", "status"] {
      write(&format!("qualify/results/{name}/{flag}"), "0\n");
    }
  }
  write("qualify/results/good/stdout.log", "ok\n");
  write("evidence/good.metrics", "prefix_ms=1 decode15_ms=2");
  write("evidence/after-good.metrics", "");
  write("evidence/bad.failed", "did not fit");
  let submit = ["manage", "queues", "--name", "live", "--observe", base];
  let registered = run(&submit, 0);
  assert_eq!(registered["rows"][0]["progress"], "2/3");
  assert_eq!(registered["rows"][0]["failed"], 1);
  assert_eq!(registered["rows"][0]["next"], "chain");
  write("evidence/plan", "good\nbad\nafter-good\nchain\n");
  let progress = run(&["manage", "queues", "--name", "live"], 0);
  let row = &progress["rows"][0];
  assert_eq!(row["progress"], "3/4");
  assert_eq!(row["done"], 1);
  assert_eq!(row["no_report"], 1);
  assert_eq!(row["running"].as_array().unwrap().len(), 0);
  let released = run(
    &[
      "manage",
      "jobs",
      "--in-queue",
      "live",
      "--name",
      "after-good",
    ],
    0,
  );
  assert_eq!(released["rows"][0]["state"], "released");
  write(
    "qualify/results/after-good/stdout.log",
    "request=1 schedule=pipeline rows=128\n\
     stage_layer=0 position=0 valid=128 begin_us=0 end_us=10\n\
     stage_layer=8 position=0 valid=128 begin_us=10 end_us=20\n\
     stage_layer=16 position=0 valid=128 begin_us=20 end_us=30\n\
     stage_layer=24 position=0 valid=128 begin_us=30 end_us=40\n",
  );
  let trace = run(
    &[
      "analyze",
      "performance",
      "--view",
      "breakdown",
      "--in-queue",
      "live",
      "--tag",
      "after-good",
    ],
    0,
  );
  assert_eq!(trace["rows"][0]["span_us"], 40);
  assert_eq!(trace["summary"]["job"], "after-good");
  // A raw trace is never a substitute for a completed measurement report.
  assert_eq!(
    run(&["manage", "queues", "--name", "live"], 0)["rows"][0]["no_report"],
    1
  );
  write("evidence/plan", "good\nbad\nchain\n");
  assert_eq!(
    run(&submit, 0)["summary"]["version"],
    registered["summary"]["version"]
  );
  run(&["manage", "queues", "--name", "live", "--pause"], 1);
  run(
    &[
      "bench",
      "operator",
      "--name",
      "gemm",
      "--target",
      "native",
      "--in-queue",
      "live",
    ],
    1,
  );
  assert_eq!(
    run(&["manage", "jobs", "--in-queue", "live", "--failed"], 0)["rows"][0]["job"],
    "bad"
  );
  assert_eq!(
    run(
      &["manage", "jobs", "--queue", "live", "--name", "good", "--log"],
      0
    )["total"],
    1
  );
  write(
    "evidence/chain.generation.json",
    r#"{"input":96,"output":2,"ids":[1,2],
    "first_mismatch_zero_based":1,"matching":1,"ttft":1.0,"wall":1.25,"ratios":{"ttft":2}}"#,
  );
  let performance = run(&["analyze", "performance", "--in-queue", "live"], 0);
  assert_eq!(performance["rows"][0]["post_first_tok_s"], 4.);
  assert!(performance["rows"][0]["ratios"].is_null());
  write(
    "evidence/chain.generation.json",
    r#"{"tag":"chain","input":96,"cap":2,"output":2,"ids":[1,2],"stop":"max_new_tokens",
    "first_mismatch_zero_based":-1,"matching":2,"expected":[1,2],"ttft_s":1.0,"wall_s":1.25}"#,
  );
  let scoped = ["analyze", "performance", "--in-queue", "live", "--input"];
  let selected = run(&[&scoped[..], &["96"]].concat(), 0);
  assert_eq!(selected["rows"][0]["cap"], 2);
  assert_eq!(selected["rows"][0]["status"], "unverified");
  assert_eq!(run(&[&scoped[..], &["64"]].concat(), 0)["total"], 0);
  write(
    "evidence/chain.generation.json",
    r#"{"input":96,"output":2,"ids":[1,2],"expected":[2,2],
    "first_mismatch_zero_based":-1,"matching":2,"ttft_s":1.0,"wall_s":1.25}"#,
  );
  run(&[&scoped[..], &["96"]].concat(), 1);
  write("qualify/halt", "fault");
  let held = run(&["manage", "queues", "--name", "live"], 0);
  assert_eq!(held["rows"][0]["state"], "safety-stop");
  assert!(held["rows"][0]["next"].is_null());
  let observed = ["manage", "jobs", "--in-queue", "live", "--name", "chain"];
  let stdout = "qualify/results/chain/stdout.log";
  write("qualify/results/chain/halt", "");
  write("qualify/results/chain/status", "143");
  write("control/stop", "Unload stalled\n");
  write("evidence/plan", "good\nbad\nchain\nanswer\n");
  let queue = ["manage", "jobs", "--in-queue", "live"];
  let held = run(&queue, 0);
  assert_eq!(held["rows"][3]["state"], "blocked");
  assert_eq!(held["summary"]["blocked_jobs"], json!(["answer"]));
  assert_eq!(held["summary"]["pending"], 0);
  assert_eq!(held["summary"]["failed"], 2);
  assert_eq!(held["summary"]["progress"], "3/4");
  let latest = run(&[&queue[..], &["--latest"]].concat(), 0);
  assert_eq!(latest["rows"][0]["job"], "chain");
  let line = "release_start stage=tail\ndestroy_mem_us=0 rc=0\n";
  write(stdout, line);
  let stopped = run(&observed, 0);
  let reason = stopped["rows"][0]["reason"].as_str().unwrap();
  assert!(reason.contains("exit 143") && reason.contains("Unload stalled"));
  assert!(reason.contains("tail has no context destroy result"));
  assert_eq!(stopped["rows"][0]["release"], false);
  write(stdout, &format!("{line}release_end stage=tail\n"));
  let done = run(&observed, 0);
  assert!(!done["rows"][0]["reason"]
    .as_str()
    .unwrap()
    .contains("no context"));
  write(stdout, "Usage: tool\nEnd of help\n");
  let rejected = run(&observed, 0);
  assert!(rejected["rows"][0]["reason"]
    .as_str()
    .unwrap()
    .contains("printed usage"));
}

#[test]
fn observed_snapshot_release_is_separate_from_acceptance_and_controls() {
  let tree = workspace("snapshot-release");
  let base = ".cache/rk1828/snapshots";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  let mark = |job: &str, key: &str| write(&format!("qualify/results/{job}/{key}"), "0\n");
  let show = || query(&tree.0, &["manage", "queues", "--name", "external"], 0);
  write("control/begin", "controller");
  write("evidence/controller.log", "nodes released\n");
  write("evidence/started", "1");
  write("evidence/plan", "initial\nexpanded\n");
  mark("initial", "start");
  query(
    &tree.0,
    &["manage", "queues", "--name", "external", "--observe", base],
    0,
  );
  assert_eq!(show()["rows"][0]["running"], json!(["initial"]));
  for name in ["initial", "expanded"] {
    for key in ["start", "status", "pass", "release", "released"] {
      mark(name, key);
    }
  }
  mark("final-check", "start");
  let checking = show();
  assert_eq!(checking["rows"][0]["control"], "final-check");
  assert_eq!(checking["rows"][0]["state"], "in-progress");
  assert_eq!(checking["rows"][0]["progress"], "2/2");
  for key in ["status", "pass", "release"] {
    mark("final-check", key);
  }
  write("evidence/finished", "1");
  assert_eq!(show()["rows"][0]["state"], "unverified");
  write("evidence/released", "1");
  let complete = show();
  let row = &complete["rows"][0];
  assert_eq!(row["owner"], "external");
  assert_eq!(row["read_only"], true);
  assert_eq!(row["state"], "released-unverified");
  assert_eq!(row["done"], 0);
  assert_eq!(row["no_report"], 2);
  assert_eq!(row["release"], "recorded");
  assert_eq!(row["eta_basis"], "finished");
  let queue = ["manage", "queues", "--name", "external", "--fields"];
  let selected = query(&tree.0, &[&queue[..], &["state,release"]].concat(), 0);
  assert_eq!(
    selected["rows"][0],
    json!({"state":"released-unverified","release":"recorded"})
  );
  let invalid = query(&tree.0, &[&queue[..], &["bad"]].concat(), 1);
  assert!(invalid["messages"]["errors"][0]
    .as_str()
    .unwrap()
    .contains("state"));
  write("qualify/results/expanded/stdout.log", "diagnostics\n");
  assert_eq!(show()["rows"][0]["diagnostic_logs"], 1);
  write("qualify/results/expanded/released", "");
  assert_eq!(show()["rows"][0]["state"], "unverified");
  assert_eq!(show()["rows"][0]["diagnostic_logs"], 0);
  mark("expanded", "released");
  write("qualify/results/expanded/status", "1");
  assert_eq!(show()["rows"][0]["state"], "unverified");
  mark("expanded", "status");
  write("evidence/plan", "initial\nexpanded\ngenerate\n");
  write("evidence/not-equal", "accuracy: expanded\n");
  write("evidence/skipped", "skipped generate: audit differs\n");
  let partial = show();
  let row = &partial["rows"][0];
  assert_eq!(row["state"], "partial");
  assert_eq!(row["progress"], "3/3");
  assert_eq!(row["counts"], json!({"invalid":1,"released":1,"skipped":1}));
  assert_eq!(row["done"], 0);
  assert_eq!(row["failed"], 1);
  assert_eq!(row["skipped"], 1);
  assert_eq!(row["no_report"], 1);
  assert!(row["issue"].as_str().unwrap().starts_with("expanded:"));
  write(
    "evidence/not-equal",
    "accuracy: expanded 77 6-m64\naccuracy: expanded 81 loaded\naccuracy: initial2 257 loaded\n",
  );
  let partial = show();
  let row = &partial["rows"][0];
  assert_eq!(row["failed"], 1);
  assert_eq!(row["accuracy_mismatches"], 1);
  assert_eq!(row["issue"], "expanded: accuracy: expanded 77 6-m64");
  write(
    "evidence/not-equal",
    "accuracy: expanded 77 6-m64\naccuracy: initial 257 loaded\n",
  );
  let failed = query(
    &tree.0,
    &["manage", "jobs", "--in-queue", "external", "--failed"],
    0,
  );
  assert_eq!(failed["total"], 2);
  assert_eq!(failed["summary"]["accuracy_mismatches"], 2);
  mark("final-check", "halt");
  assert_eq!(show()["rows"][0]["state"], "safety-stop");
  assert_eq!(show()["rows"][0]["diagnostic_logs"], 0);
}

#[test]
fn local_build_profiles_preserve_old_jobs_and_reject_remote_debug() {
  let tree = workspace("build-mode");
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let build = [
    "compile", "program", "--target", "native", "--name", "runtime",
  ];
  let preview = |opts: &[&str]| run(&[&build[..], &["--dry-run"], opts].concat(), 0);
  assert_eq!(preview(&[])["rows"][0]["build_mode"], "Release");
  assert_eq!(preview(&["--debug"])["rows"][0]["build_mode"], "Debug");
  run(
    &[
      "compile",
      "program",
      "--target",
      "native",
      "--name",
      "compiler-smoke",
      "--debug",
      "--dry-run",
    ],
    1,
  );
  run(
    &[
      "bench",
      "program",
      "--name",
      "cli",
      "--target",
      "native",
      "--debug",
      "--dry-run",
    ],
    1,
  );
  assert!(!tree.0.join(".cache").exists());

  let submit = |name: &str, flags: &[&str]| {
    run(
      &[&build[..], &["--enqueue", "--job-name", name], flags].concat(),
      0,
    )
  };
  submit("default-runtime", &[]);
  submit("new-runtime", &[]);
  submit("debug-runtime", &["--debug"]);
  let path = tree.0.join(".cache/specferry/scheduler/state.json");
  let mut state: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
  let old = &mut state["jobs"]["job-000000000001"]["task"];
  old.as_object_mut().unwrap().remove("build_mode");
  fs::write(path, state.to_string()).unwrap();
  let jobs = run(
    &[
      "manage",
      "jobs",
      "--in-queue",
      "compile",
      "--fields",
      "job,build_mode",
    ],
    0,
  );
  for (job, mode) in [
    ("default-runtime", "Release"),
    ("new-runtime", "Release"),
    ("debug-runtime", "Debug"),
  ] {
    let row = jobs["rows"]
      .as_array()
      .unwrap()
      .iter()
      .find(|r| r["job"] == job)
      .unwrap();
    assert_eq!(row["build_mode"], mode);
  }
}

#[test]
fn cli_build_is_external_and_never_submits_a_job() {
  let tree = workspace("external-cli-build");
  let build = ["compile", "program", "--name", "cli", "--target", "native"];
  for option in ["--dry-run", "--enqueue", "--debug"] {
    query(&tree.0, &[&build[..], &[option]].concat(), 2);
  }
  assert!(!tree.0.join(".cache").exists());
  assert!(!tree.0.join("build").exists());
}

#[test]
fn workspace_filters_and_format_preview_are_read_only() {
  let tree = workspace("developer-preview");
  let run = |args: &[&str], code| {
    query(
      &tree.0,
      &[&["manage", "workspace", "--dry-run"][..], args].concat(),
      code,
    )
  };
  let tests = run(&["--test", "--filter", "observed_"], 0);
  let command = tests["rows"][0]["command"].as_str().unwrap();
  assert!(command.contains("-p specferry-inference -p specferry-supervise"));
  assert_eq!(tests["summary"]["build_mode"], "Release");
  assert!(tests["rows"][0]["command"]
    .as_str()
    .unwrap()
    .contains(" --release"));
  let debug = run(&["--test", "--debug"], 0);
  assert_eq!(debug["summary"]["build_mode"], "Debug");
  assert!(!debug["rows"][0]["command"]
    .as_str()
    .unwrap()
    .contains(" --release"));
  run(&["--debug"], 2);
  run(&["--test", "--publish-cli"], 2);
  let soc = run(&["--test", "--target", "np101-soc", "--debug"], 0);
  assert_eq!(soc["total"], 1);
  assert_eq!(soc["summary"]["build_mode"], "Debug");
  assert_eq!(soc["summary"]["compile_only"], true);
  let command = soc["rows"][0]["command"].as_str().unwrap();
  assert!(command.contains("-p specferry-np101 --lib --target riscv64gc-unknown-linux-gnu"));
  assert!(command.ends_with(" --no-run") && !command.contains(" --release"));
  assert!(tests["rows"][0]["command"]
    .as_str()
    .unwrap()
    .ends_with(" observed_"));
  run(&["--test", "--filter", "--list"], 2);
  run(&["--test", "--filter", ""], 1);
  let checks = run(&["--check-format"], 0);
  assert_eq!(checks["total"], 4);
  assert!(checks["rows"]
    .as_array()
    .unwrap()
    .iter()
    .all(|r| r["status"] == "preview"));
  assert!(!tree.0.join("build").exists());
}

#[test]
fn observed_dialogue_requires_verified_slots_and_release() {
  let tree = workspace("observed-dialogue");
  let base = ".cache/rk1828/dialogue";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  write("control/begin", "controller");
  write("evidence/controller.log", "controller");
  write("evidence/plan", "case\n");
  for k in ["start", "status", "pass", "release"] {
    write(&format!("qualify/results/case/{k}"), "0");
  }
  let q = json!({"slot":1,"tag":"one","cap":1,"ids":[42]});
  let a = json!({"slot":1,"tag":"one","cap":1,"input_ids":[42],"ids":[3],
    "stop":"max_new_tokens","ttft_s":0.2,"wall_s":0.2});
  write("evidence/case/requests.jsonl", &q.to_string());
  write("evidence/case/answers.jsonl", &a.to_string());
  let mut row = a;
  row["first_id"] = json!(3);
  row["input"] = json!(1);
  row["output"] = json!(1);
  row["accepted"] = json!(true);
  row["guard_released"] = json!(true);
  let report = |r| {
    write(
      "evidence/case-comparison.json",
      &json!({"accepted":true,"rows":[r]}).to_string(),
    )
  };
  report(row.clone());
  query(
    &tree.0,
    &["manage", "queues", "--name", "external", "--observe", base],
    0,
  );
  let done =
    || query(&tree.0, &["manage", "queues", "--name", "external"], 0)["rows"][0]["done"].clone();
  assert_eq!(done(), 0);
  write("qualify/results/case/released", "1");
  assert_eq!(done(), 1);
  write("evidence/plan", "case\ncase-alt\n");
  write("evidence/case-alt/requests.jsonl", &q.to_string());
  write("evidence/not-equal", "accuracy: case 77 6-m64\n");
  let result = query(&tree.0, &["manage", "queues", "--name", "external"], 0);
  assert_eq!(result["rows"][0]["accuracy_mismatches"], 1);
  write("evidence/plan", "case\n");
  write("evidence/not-equal", "");
  row["unequal_files"] = json!(["layer"]);
  report(row.clone());
  assert_eq!(done(), 0);
  row["unequal_files"] = json!([]);
  row["tag"] = json!("other");
  report(row);
  assert_eq!(done(), 0);
  write("evidence/case-comparison.json", "{");
  assert_eq!(done(), 0);
  let queue = query(&tree.0, &["manage", "queues", "--name", "external"], 0);
  assert_eq!(queue["rows"][0]["unverified_report"], 1);
  assert_eq!(queue["rows"][0]["no_report"], 0);
}

#[test]
fn observed_dialogue_checkpoint_pair_requires_both_reports_and_actual_answers() {
  let tree = workspace("observed-checkpoints");
  let base = ".cache/rk1828/checkpoints";
  let write = |key: &str, data: &str| tree.write(&format!("{base}/{key}"), data);
  for file in [
    "control/begin",
    "evidence/controller.log",
    "evidence/finished",
    "evidence/released",
  ] {
    write(file, "1");
  }
  write("evidence/plan", "test-wide\ntest-fit\n");
  let q = json!({"slot":1,"tag":"turn","cap":1,"ids":[42,43],"history":"retain"});
  let mut a = json!({"slot":1,"tag":"turn","cap":1,"input_ids":[42,43],"ids":[3],
    "history":"retain","reused_tokens":1,"new_prefill_tokens":1,"same_input":true,
    "same_output":true,"answer":"ok","stop":"eos","ttft_s":0.2,"wall_s":0.2});
  let row = json!({"tag":"turn","cap":1,"input":2,"output":1,"first_id":3,
    "correct":true,"answer":"ok","stop":"eos","reused":1,"new":1,"status":"checkpoint",
    "checkpoint_rows":1,"ttft_s":0.2,"wall_s":0.2});
  let mut pair = json!({"accepted":true,"final":false,"identical":[{
    "tag":true,"input_ids":true,"ids":true,"stop":true,"history":true,
    "reused_tokens":true,"new_prefill_tokens":true,"status":true,"checkpoint_rows":true
  }]});
  for (role, job) in [("baseline", "test-wide"), ("candidate", "test-fit")] {
    for flag in ["status", "pass", "release", "released"] {
      write(&format!("qualify/results/{job}/{flag}"), "0");
    }
    write(&format!("evidence/{job}/requests.jsonl"), &q.to_string());
    write(&format!("evidence/{job}/answers.jsonl"), &a.to_string());
    pair[role] = json!({"tag":job,"accepted":true,"reused_checkpoint":true,
      "sum_ttft_s":0.2,"sum_wall_s":0.2,"rows":[row]});
    write(
      &format!("evidence/{job}-comparison.json"),
      &pair[role].to_string(),
    );
  }
  write("evidence/test-wide.metrics", "unverified raw metrics");
  query(
    &tree.0,
    &["manage", "queues", "--name", "check", "--observe", base],
    0,
  );
  let show = || query(&tree.0, &["manage", "jobs", "--in-queue", "check"], 0)["summary"].clone();
  let incomplete = show();
  assert_eq!(incomplete["unverified_report"], 2);
  assert_eq!(incomplete["state"], "released-unverified");
  write("evidence/test-comparison.json", &pair.to_string());
  assert_eq!(show()["done"], 2);
  let perf = || {
    query(
      &tree.0,
      &[
        "analyze",
        "performance",
        "--in-queue",
        "check",
        "--tag",
        "test-fit",
      ],
      0,
    )
  };
  let turns = perf();
  assert_eq!(turns["total"], 1);
  assert_eq!(turns["rows"][0]["workload"], "turn");
  assert_eq!(turns["rows"][0]["ttft_s"], 0.2);
  assert_eq!(turns["rows"][0]["qualified"], false);
  write("qualify/results/test-fit/released", "");
  assert_eq!(show()["done"], 0);
  write("qualify/results/test-fit/released", "1");
  // The generated text and first token still match, but the actual prompt changed.
  a["input_ids"][1] = json!(44);
  write("evidence/test-fit/answers.jsonl", &a.to_string());
  assert_eq!(show()["done"], 0);
  a["input_ids"][1] = json!(43);
  write("evidence/test-fit/answers.jsonl", &a.to_string());
  pair["identical"][0]["ids"] = json!(false);
  write("evidence/test-comparison.json", &pair.to_string());
  assert_eq!(show()["done"], 0);
  write("evidence/not-equal", "accuracy: test\n");
  assert_eq!(show()["failed"], 2);
}

#[test]
fn observed_generation_batches_recompute_rates_and_keep_unverified_results_separate() {
  let tree = workspace("observed-requests");
  let root = ".cache/rk1828/requests";
  let run = |args: &[&str], code| query(&tree.0, args, code);
  tree.write(&format!("{root}/evidence/plan"), "first\n");
  let record = |i: u32, n: u32| {
    json!({
      "tag":"first","index":i,"input":4,"cap":2,"output":n,
      "ttft_s":0.1,"wall_s":0.6,"ids":[5,4],"stop":"eos","invalid":"",
      "post_first_tok_s":99.0,"status":"matched","ratios":"unchecked"
    })
  };
  let file = format!("{root}/evidence/first.generation.jsonl");
  tree.write(&file, &format!("{}\n{}\n", record(1, 2), record(2, 2)));
  run(
    &["manage", "queues", "--name", "batch", "--observe", root],
    0,
  );
  let args = ["analyze", "performance", "--in-queue", "batch"];
  assert_eq!(run(&args, 0)["rows"][0]["status"], "unverified");
  for proof in ["status", "pass", "release"] {
    tree.write(&format!("{root}/qualify/results/first/{proof}"), "0\n");
  }
  let rows = &run(&args, 0)["rows"];
  assert_eq!(rows[1]["post_first_tok_s"], 2.);
  assert_eq!(rows[1]["status"], "measured");
  assert!(rows[1]["ratios"].is_null());
  let outputs = run(&["analyze", "output", "--in-queue", "batch"], 0);
  assert_eq!(outputs["rows"][1]["ids"], json!([5, 4]));
  tree.write(&file, &record(1, 3).to_string());
  run(&args, 1);
}

#[test]
fn independent_prefill_profiles_use_supervisor_and_exclude_invalid_results() {
  use std::os::unix::fs::PermissionsExt;
  let tree = workspace("prefill-profiles");
  tree.write(
    ".specferry/local.toml",
    "[supervisors]\nhybrid='mock'\nexpert='mock'\n",
  );
  tree.write(
    ".specferry/catalog.toml",
    r#"
[artifacts.hybrid]
name = "qwen4-9b-a3b"
target = "rk1828"
profile = "qwen4-hybrid-w8"
deployment = "fixture"
files = ["sample"]
[artifacts.hybrid.settings]
backend = "llm-session"
precision = "w8a16"
devices = ["a","b","c","d"]
context-capacity = 128
[artifacts.expert]
name = "qwen4-9b-a3b"
target = "rk1828"
profile = "qwen4-shared-expert-w8"
deployment = "fixture"
files = ["sample"]
[artifacts.expert.settings]
backend = "specferry"
precision = "w8a16"
devices = ["a"]
layers = "0"
component = "shared-expert"
[workloads.text]
requests = "text.tsv"
[workloads.rows]
requests = "rows.tsv"
"#,
  );
  tree.write("sample", "ok");
  tree.write(
    "text.tsv",
    "tag\tkind\tcap\tseconds\tids\na\trequest\t2\t20\t1\nb\trequest\t2\t20\t2\n",
  );
  tree.write("rows.tsv", "tag\tcase\tseconds\nsplit\tjoined-1-64-1\t20\n");
  fs::write(
    tree.0.join("expected.f32"),
    1f32.to_le_bytes().repeat(16 * 2048),
  )
  .unwrap();
  fs::write(
    tree.0.join("sharded.f16"),
    0x3c00u16.to_le_bytes().repeat(128 * 2048),
  )
  .unwrap();
  tree.write(
    "mock",
    concat!(
      r#"#!/bin/sh
set -eu
cd "$1"
echo fixture > deployment
echo 0 > status
touch pass released
case "$3" in
 qwen4-hybrid-w8)
   test "$5" = 2
   echo "1 9" >expected.ids
   echo "ids=[$(cat "$4"), 9] ttft_s=1 wall_s=1.25" >stdout.log ;;
 qwen4-shared-expert-w8)
   test "$4" = joined-1-64-1
   mkdir outputs
   awk 'BEGIN{for(i=1;i<=16;i++)print "sharded,"i",1000,0,3000,700,800"}' >stdout.log
   cp "$(dirname "$0")/expected.f32" .
   cp "$(dirname "$0")/sharded.f16" outputs/ ;;
 *) exit 1 ;;
esac
"#,
      include_str!("../../fixtures/specferry/schedule/monitor.sh")
    ),
  );
  fs::set_permissions(tree.0.join("mock"), fs::Permissions::from_mode(0o700)).unwrap();
  let run = |args: &[&str], code| query(&tree.0, args, code);
  let mixed = run(
    &["manage", "artifacts", "--deployed", "--name", "hybrid"],
    0,
  );
  assert_eq!(mixed["rows"][0]["backend"], "mixed");
  for backend in ["llm-session", "specferry"] {
    let rejected = run(
      &[
        "bench",
        "model",
        "--artifact",
        "hybrid",
        "--workload",
        "text",
        "--backend",
        backend,
        "--dry-run",
      ],
      1,
    );
    assert!(rejected.to_string().contains("hybrid deployment"));
  }
  for (name, load) in [("hybrid", "text"), ("expert", "rows")] {
    let args = [
      "bench",
      "model",
      "--artifact",
      name,
      "--workload",
      load,
      "--job-name",
      name,
      "--enqueue",
    ];
    assert_eq!(run(&args, 0)["rows"][0]["state"], "pending");
  }
  run(&["manage", "queues", "--run"], 0);
  let rows = run(&["manage", "jobs", "--in-queue", "bench"], 0);
  assert_eq!(rows["rows"][0]["state"], "invalid", "{rows}");
  assert_eq!(rows["rows"][1]["state"], "done", "{rows}");
  let results = |name| run(&["analyze", "performance", "--of-job", name], 0);
  let text = results("hybrid");
  assert_eq!(text["total"], 1);
  assert_eq!(text["rows"][0]["post_first_tok_s"], 4.);
  assert_eq!(text["rows"][0]["backend"], "mixed");
  assert_eq!(text["rows"][0]["status"], "diagnostic");
  assert_eq!(text["summary"]["attempt"], 1);
  let expert = results("expert");
  assert_eq!(expert["rows"][0]["graph_us"], 1.);
  assert_eq!(expert["rows"][0]["wall_us"], 3.);
  assert!(expert["rows"][0].get("ttft_s").is_none());
}
