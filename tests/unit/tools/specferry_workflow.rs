use super::{query, Scratch};
use serde_json::json;
use std::fs;

fn workspace(name: &str) -> Scratch {
  let tree = Scratch::new(name);
  tree.write("CMakeLists.txt", "");
  tree.write("tools/benchmark/fixture", "");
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
  assert_eq!(
    run(&["compile", "model", "--name", "opt-350m", "--dry-run"], 0)["summary"]["eligible"],
    0
  );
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
  run(&["analyze", "compilation", "--job", "independent"], 1);
  run(&["manage", "jobs", "--name", "independent", "--log"], 0);
  run(&["manage", "jobs", "--name", "independent", "--cancel"], 1);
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
#[test]
fn supervised_queue_separates_bad_values_from_release_failures() {
  use std::os::unix::fs::PermissionsExt;
  let tree = workspace("workflow-monitor");
  tree.write(".specferry/local.toml", "[supervisors]\nfixture='mock'\n");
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
[workloads.case]
requests = "inputs.tsv"
"#,
  );
  tree.write(
    "inputs.tsv",
    "tag\tkind\tcap\tseconds\tids\nx\trequest\t2\t10\t1\n",
  );
  let supervisor = concat!(
    include_str!("../../fixtures/specferry/schedule/supervisor.sh"),
    r#"
case "$(cat "$4")" in
  3) exit 0 ;;
  2) echo all-zero > numerical-invalid ;;
esac
for run in nodes measured; do
  dir=monitor/results/$run
  mkdir -p "$dir/pre"
  (
    cd "$dir"
    echo 0 > status
    echo yes > pass
    echo yes > released
    for phase in before release delayed; do echo 0 > cma-$phase; done
    for device in 0 1 2 3; do
      echo 'Chip Health: OK' >> health
      echo 'Free DDR Capacity(MB): 5083.70' >> memory
      echo "Device ID: $device" >> pcie_err
      awk 'BEGIN{for(i=0;i<28;i++) print "counter: 0"}' >> pcie_err
    done
    cp memory pre/memory
  )
done
"#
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
