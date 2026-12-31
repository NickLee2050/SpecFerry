use super::{query, Options, Report, Scratch, RESULTS_HEADER};
use serde_json::{json, Value};
use std::process::Command;

#[test]
fn paired_policies_require_post_release_review_and_matching_inputs() {
  let d = Scratch::new("paired-policies");
  d.write("Cargo.toml", "");
  d.write("framework/inference/fixture", "");
  let root = ".cache/rk1828/policies";
  let put = |name: &str, data: &str| d.write(&format!("{root}/{name}"), data);
  for name in [
    "control/begin",
    "evidence/controller.log",
    "evidence/finished",
    "evidence/released",
  ] {
    put(name, "1");
  }
  put("evidence/plan", "qa-a\nqa-b\n");
  let q = json!({"slot":1,"tag":"continued","cap":1,"ids":[42,43],"history":"retain"});
  let a = json!({"slot":1,"tag":"continued","cap":1,"input_ids":[42,43],"ids":[3],
    "history":"retain","reused_tokens":1,"new_prefill_tokens":1,"same_input":true,
    "same_output":true,"answer":"ok","stop":"eos","ttft_s":0.2,"wall_s":0.2});
  let mut pair = json!({"accepted":true,"final":false,"identical":[{
    "input_ids":true,"ids":true,"stop":true,"cap":true,"answer":true,
    "history":true,"reused_tokens":true,"new_prefill_tokens":true
  }]});
  for (field, key) in [("baseline", "qa-a"), ("candidate", "qa-b")] {
    for marker in ["pass", "release", "released", "status"] {
      put(&format!("qualify/results/{key}/{marker}"), "0");
    }
    let policy = if key == "qa-a" {
      "--all64"
    } else {
      "--adaptive-widths"
    };
    let data = json!({"batch":key,"flags":[policy],"answer_check":true,"accepted":true,"rows":[{
      "tag":"continued","valid":true,"answer":"ok","reused":1,"new":1,"input":2,
      "first_id":3,"output":1,"cap":1,"stop":"eos","status":"checkpoint",
      "checkpoint_rows":1,"ttft_s":0.2,"wall_s":0.2}]});
    put(
      &format!("evidence/{key}-comparison.json"),
      &data.to_string(),
    );
    pair[field] = data;
    put(&format!("evidence/{key}/requests.jsonl"), &q.to_string());
    put(&format!("evidence/{key}/answers.jsonl"), &a.to_string());
    put(
      &format!("evidence/{key}/command.json"),
      &json!(["runner", "--pipeline", policy, "--request-channel"]).to_string(),
    );
  }
  let invoke = |args: &[&str]| query(&d.0, args, 0);
  let done = || invoke(&["manage", "jobs", "--in-queue", "check"])["summary"]["done"].clone();
  put("evidence/qa-policy-comparison.json", &pair.to_string());
  invoke(&["manage", "queues", "--name", "check", "--observe", root]);
  assert_eq!(done(), 0);
  pair["final"] = json!(true);
  put(
    "evidence/qa-policy-final-comparison.json",
    &pair.to_string(),
  );
  assert_eq!(done(), 2);
  for flags in [
    vec!["--adaptive-widths"],
    vec!["--all64", "--reset-policies", "adaptive"],
    vec!["--all64", "--all64"],
    vec!["--all64", "--adaptive-widths"],
  ] {
    let mut cmd = vec!["runner", "--pipeline"];
    cmd.extend(flags);
    cmd.push("--request-channel");
    put("evidence/qa-a/command.json", &json!(cmd).to_string());
    assert_eq!(done(), 0);
  }
  put(
    "evidence/qa-a/command.json",
    r#"["runner","--pipeline","--all64","--request-channel"]"#,
  );
  for job in ["qa-a", "qa-b"] {
    for (file, entry) in [("requests", &q), ("answers", &a)] {
      put(
        &format!("evidence/{job}/{file}.jsonl"),
        &entry.to_string().replace("retain", "reset"),
      );
    }
  }
  assert_eq!(done(), 0);
  for job in ["qa-a", "qa-b"] {
    put(&format!("evidence/{job}/requests.jsonl"), &q.to_string());
    put(&format!("evidence/{job}/answers.jsonl"), &a.to_string());
  }
  assert_eq!(done(), 2);
  put(
    "evidence/qa-b/answers.jsonl",
    &a.to_string().replace("43", "44"),
  );
  assert_eq!(done(), 0);
}

#[test]
fn single_load_requires_matching_reset_order_and_post_release_records() {
  let d = Scratch::new("single-load");
  d.write("Cargo.toml", "");
  d.write("framework/inference/fixture", "");
  let root = ".cache/rk1828/single-load";
  let put = |name: &str, data: &str| d.write(&format!("{root}/{name}"), data);
  for name in [
    "control/begin",
    "evidence/controller.log",
    "evidence/finished",
    "evidence/released",
  ] {
    put(name, "1");
  }
  put("evidence/plan", "choices\n");
  for marker in ["pass", "release", "released", "status"] {
    put(&format!("qualify/results/choices/{marker}"), "0");
  }
  let policies = ["all64", "adaptive", "all64"];
  let mut requests = String::new();
  let mut answers = String::new();
  let mut groups = Vec::new();
  for (i, policy) in policies.iter().enumerate() {
    let mut q = json!({"slot":i+1,"policy":policy,"tag":i.to_string(),"cap":1,"history":"reset"});
    let mut a = q.clone();
    q["ids"] = json!([7]);
    for (key, value) in json!({"input_ids":[7],"ids":[2],"answer":"ok","stop":"eos",
        "same_input":true,"same_output":true,"new_prefill_tokens":1,"reused_tokens":0,
        "wall_s":0.1,"ttft_s":0.1})
    .as_object()
    .unwrap()
    {
      a[key] = value.clone();
    }
    requests.push_str(&format!("{q}\n"));
    answers.push_str(&format!("{a}\n"));
    groups.push(json!({"valid":true,"policy":policy,"rows":[{
      "slot":i+1,"tag":q["tag"],"cap":1,"status":"reset","answer":"ok","input":1,
      "reused":0,"new":1,"first_id":2,"stop":"eos","output":1,"ttft_s":0.1,"wall_s":0.1,
      "checkpoint_save_s":0.01,"checkpoint_restore_s":0.0,"valid":true,"differences":[]
    }]}));
  }
  put("evidence/choices/requests.jsonl", &requests);
  put("evidence/choices/answers.jsonl", &answers);
  put(
    "evidence/choices/command.json",
    &json!([
      "runner",
      "--pipeline",
      "--adaptive-widths",
      "--reset-policies",
      policies.join(","),
      "--request-channel"
    ])
    .to_string(),
  );
  let log = "qualify/results/choices/stdout.log";
  put(
    log,
    "reset_policy=all64\nreset_policy=adaptive\nreset_policy=all64\n",
  );
  let mut report = json!({"accepted":true,"batch":"choices","executed":3,"planned":3,
    "groups":groups,"reset_policies":policies,"budget_stop":false,
    "final":false,"reproducible":true});
  put("evidence/choices-comparison.json", &report.to_string());
  query(
    &d.0,
    &["manage", "queues", "--name", "check", "--observe", root],
    0,
  );
  let done =
    || query(&d.0, &["manage", "jobs", "--in-queue", "check"], 0)["summary"]["done"].clone();
  assert_eq!(done(), 0);
  report["final"] = json!(true);
  put(
    "evidence/choices-final-comparison.json",
    &report.to_string(),
  );
  assert_eq!(done(), 1);
  put(
    log,
    "reset_policy=all64\nreset_policy=all64\nreset_policy=all64\n",
  );
  assert_eq!(done(), 0);
}

#[test]
fn target_identity_survives_summary_coverage_and_cross_target_comparison() {
  let d = Scratch::new("target-identity");
  let sample = r#"{"tokens":[1],"total_seconds":1,"first_token_seconds":1}"#;
  d.write("device/measured.0.json", sample);
  d.write("board/native/measured.0.json", sample);
  d.write("unlabeled.json", sample);
  d.write("stats/platform.json", r#"{"target":"soc"}"#);
  d.write(
    "stats/result.json",
    r#"{"performance":{"measured_requests":1,"generated_tokens":1,"ttft_seconds":1,
                        "output_tokens_per_second":1}}"#,
  );
  let report = query(&d.0.join("stats"), &["analyze", "coverage"], 0);
  assert_eq!(report["rows"][0]["target"], "np101-soc");
  assert_eq!(report["rows"][0]["summary"], 1);
  assert_eq!(report["rows"][0]["executed"], 0);
  let ep = d.0.join("device/measured.0.json");
  let soc = d.0.join("board/native/measured.0.json");
  let compare = |path: &std::path::Path, target: &str| {
    query(
      path,
      &[
        "analyze",
        "performance",
        "--view",
        "compare",
        "--candidate",
        soc.to_str().unwrap(),
        "--target",
        target,
      ],
      0,
    )
  };
  let pair = compare(&ep, "np101-ep,np101-soc");
  assert_eq!(pair["rows"][0]["base_target"], "np101-ep");
  assert_eq!(pair["rows"][0]["new_target"], "np101-soc");
  assert!(pair["rows"][0]["ttft_x"].is_null());
  assert_eq!(compare(&ep, "np101-ep")["total"], 0);
  assert_eq!(compare(&d.0.join("unlabeled.json"), "rk1828")["total"], 0);
}

#[test]
fn compact_markdown_and_json_account_for_missing_and_omitted_values() {
  let mut r = Report::new(&["name", "reason"]);
  r.rows = vec![json!({"name":"x","reason":""}), json!({"name":"y"})];
  let opts = Options {
    compact: true,
    limit: std::num::NonZeroUsize::new(1),
    ..Default::default()
  };
  let mut output = vec![];
  r.write(&opts, &mut output).unwrap();
  let text = String::from_utf8(output).unwrap();
  assert!(text.ends_with("x\t\n"));
  let mut output = vec![];
  r.markdown(&opts, &mut output).unwrap();
  assert!(String::from_utf8(output).unwrap().contains("omitted=1"));
  for (args, code) in [
    (["manage", "jobs", "--name", "does-not-exist"], 1),
    (["analyze", "performance", "--limit", "0"], 2),
    (["analyze", "performance", "--view", "compare"], 2),
  ] {
    let result = Command::new(env!("CARGO_BIN_EXE_specferry"))
      .args(args)
      .arg("--json")
      .output()
      .unwrap();
    assert_eq!(result.status.code(), Some(code));
    let error: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(error["incomplete"], true);
    assert_eq!(error["summary"]["exit_code"], code);
    assert!(error["messages"]["errors"][0].is_string());
  }
}

fn proof(tree: &Scratch, root: &str, job: &str, start: &str, end: &str) {
  for (key, value) in [
    ("status", "0"),
    ("start", start),
    ("pass", end),
    ("release", "released"),
  ] {
    tree.write(&format!("{root}/qualify/results/{job}/{key}"), value);
  }
}

#[test]
fn validation_requires_independent_checks_for_exact_workloads() {
  let tree = Scratch::new("validation");
  tree.write("raw/run.log", "recorded checks");
  tree.write(
    "raw/tensor.json",
    r#"{"incomplete":false,"summary":{"passed":false,"elements":4,"failed_elements":1}}"#,
  );
  let args = [
    "analyze",
    "coverage",
    "--view",
    "validation",
    "--precision",
    "w6",
  ];
  let record = |stage, changes: Value| {
    let mut row = json!({
      "feature":"prefill","model":"demo","decoder":"w6a16","stage":stage,
      "deployment":"a","compile_backend":"specferry","execution_backend":"specferry",
      "capacity":2048,"input":128,"cap":16,"request_id":"museum","source":"raw/run.log",
      "release":"verified","numerics":"passed","quality":"passed","state_match":true,
      "reset_match":true,"stop":"eos","output":12
    });
    row
      .as_object_mut()
      .unwrap()
      .extend(changes.as_object().unwrap().clone());
    row.to_string()
  };
  let lines = [
    record("local", json!({})),
    record("expanded", json!({})),
    record("full", json!({})),
    record("full", json!({"deployment":"b"})),
    record(
      "expanded",
      json!({"request_id":"rail","source":"raw/tensor.json"}),
    ),
    record("expanded", json!({"request_id":"rail"})),
    record("local", json!({"input":129,"release":null})),
    record("local", json!({"input":129,"numerics":null})),
    record(
      "full",
      json!({"segments":[{"backend":"Session","timed":false}]}),
    ),
    record("full", json!({"cap":32,"stop":"max_new_tokens"})),
    record("local", json!({"decoder":"w4a16"})),
  ];
  tree.write("validation.jsonl", &lines.join("\n"));
  let report = query(&tree.0, &args, 0);
  let summary = &report["summary"];
  assert_eq!(report["total"], 6);
  assert_eq!(summary["records"], 10);
  assert_eq!(summary["complete"], 1);
  assert_eq!(summary["expanded"]["failed"], 1);
  assert_eq!(summary["local"]["missing"], 1);
  assert_eq!(summary["full"]["diagnostic"], 1);
  assert_eq!(summary["full"]["missing"], 1);
  let rows = report["rows"].as_array().unwrap();
  assert!(rows
    .iter()
    .any(|r| r["backend"] == "mixed" && r["next"] == "use-pure-path"));
  assert!(rows
    .iter()
    .any(|r| r["deployment"] == "b" && r["next"] == "test-local"));
  let released = rows.iter().find(|r| r["input"] == 129).unwrap();
  assert_eq!(released["next"], "verify-release");
  assert_eq!(
    released["checks"],
    json!(["local:release", "local:numerics"])
  );
  let split = [
    record("local", json!({})),
    record("expanded", json!({"input":129})),
    record("full", json!({"request_id":"rail","ids_match":true})),
    record(
      "full",
      json!({"request_id":"bad","quality":"failed","ids_match":true}),
    ),
    record(
      "full",
      json!({"request_id":"no-kv","state_match":null,"ids_match":true}),
    ),
    record(
      "full",
      json!({"request_id":"unsafe","release":null,"ids_match":true}),
    ),
    record("full", json!({"status":"skipped"})),
    record("full", json!({"backend":"mixed","ids_match":true})),
  ];
  tree.write("split.jsonl", &split.join("\n"));
  let features = query(
    &tree.0.join("split.jsonl"),
    &["analyze", "coverage", "--view", "validation", "--features"],
    0,
  );
  assert_eq!(features["summary"]["complete"], 0);
  assert_eq!(features["total"], 2);
  let pure = features["rows"]
    .as_array()
    .unwrap()
    .iter()
    .find(|r| r["backend"] == "specferry")
    .unwrap();
  assert_eq!(pure["local"], "1/1");
  assert_eq!(pure["expanded"], "1/1");
  assert_eq!(pure["full"], "1/4");
  assert_eq!(pure["ids"], "3/4");
  assert_eq!(pure["answers"], "2/4");
  assert!(features["rows"]
    .as_array()
    .unwrap()
    .iter()
    .any(|r| r["backend"] == "mixed" && r["ids"] == "0/1" && r["answers"] == "0/1"));
  assert_eq!(pure["stage_counts"]["full"]["failed"], 1);
  assert_eq!(pure["complete"], 0);
  let partial = record("local", json!({"source":"other.log"}));
  tree.write("missing.jsonl", &format!("{}\n{{}}", partial));
  let report = query(&tree.0.join("missing.jsonl"), &args, 1);
  assert_eq!(report["incomplete"], true);
  assert_eq!(report["rows"][0]["local"], "missing");
  assert_eq!(report["rows"][0]["checks"], json!(["local:source"]));
}

#[test]
fn duplicate_observers_repeated_setup_and_overlap() {
  let tree = Scratch::new("observed evidence");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  let cli = |args: &[&str]| query(&tree.0, args, 0);
  for (name, second, start, end) in [
    (
      "batch",
      Some(2.),
      "2026-12-26T23:59:55,000+08:00",
      "2026-12-27T00:00:05+08:00",
    ),
    (
      "edges",
      None,
      "2026-12-26T16:00:00Z",
      "2026-12-26T16:00:15Z",
    ),
  ] {
    let root = format!(".cache/rk1828/{name}");
    tree.write(&format!("{root}/evidence/plan"), "run\n");
    proof(&tree, &root, "run", start, end);
    let sample = |index, input, setup: Option<f64>| {
      json!({
        "tag":"run","index":index,"input":input,"output":2,"cap":2,"stop":"eos",
        "ids":[3,4],"wall_s":1.5,"ttft_s":1.0,"invalid":"","setup_s":setup,"reset_s":0.125,
        "backend":"llm-session","status":"matched","ratios":{"ttft":99.}
      })
    };
    let data = format!("{}\n{}\n", sample(1, 4, Some(2.)), sample(2, 8, second));
    for ext in ["generation.jsonl", "metrics"] {
      tree.write(&format!("{root}/evidence/run.{ext}"), &data);
    }
    cli(&["manage", "queues", "--name", name, "--observe", &root]);
  }
  cli(&[
    "manage",
    "queues",
    "--name",
    "alias",
    "--observe",
    ".cache/rk1828/batch",
  ]);
  let args = [
    "analyze",
    "performance",
    "--in-queue",
    "batch,edges",
    "--in-queue",
    "alias",
  ];
  let all = cli(&args);
  let summary = &all["summary"];
  assert_eq!(all["total"], 4);
  assert_eq!(summary["loads"], 2);
  assert_eq!(summary["duplicate_observations"], 1);
  assert_eq!(summary["generation_s"], 6.);
  assert_eq!(summary["setup_s"], 4.);
  assert_eq!(summary["reset_s"], 0.5);
  assert_eq!(summary["supervised_s"], 25.);
  assert_eq!(summary["elapsed_s"], 20.);
  assert_eq!(all["rows"][0]["backend"], "unknown");
  assert_eq!(all["rows"][0]["qualified"], false);
  assert!(all["rows"][0]["ratios"].is_null());
  let filtered = cli(&[&args[..], &["--input", "8"]].concat());
  assert_eq!(filtered["summary"]["setup_s"], 4.);
  assert_eq!(filtered["total"], 2);
  let breakdown = cli(&[&args[..], &["--view", "breakdown"]].concat());
  assert_eq!(breakdown["total"], 4);
  let coverage = cli(&["analyze", "coverage", "--in-queue", "batch,alias"]);
  assert_eq!(coverage["summary"]["qualified"], 0);
  assert_eq!(coverage["total"], 2);
}

#[test]
fn raw_legacy_ratios_and_partial_replay_never_count_as_generation() {
  let tree = Scratch::new("observed traces");
  tree.write("evidence/plan", "head\ndual\nunknown\n");
  let run = || query(&tree.0, &["analyze", "performance"], 0);
  let sample = json!({
    "tag":"head","input":96,"output":2,"ids":[1,2],"expected":[1,2],
    "cap":2,"matching":2,"first_mismatch_zero_based":-1,"stop":"max_new_tokens",
    "depth":1,"events":[["g36",1,300]],"ttft_s":1.,"wall_s":2.,
    "ratios":{"ttft":50.},"trace":true,
  });
  tree.write("evidence/head.metrics", &sample.to_string());
  tree.write(
    "evidence/dual.metrics",
    &json!({
      "tag":"dual","input":384,"token":100,"bad_router_rows":0,"captured":360,"scope":"traced"
    })
    .to_string(),
  );
  tree.write("evidence/nodes.metrics", "rc 0 devices 1\nquery rc=0\n");
  tree.write("evidence/unknown.metrics", "unknown data");
  let traces = run();
  assert_eq!(traces["total"], 4);
  let rows = &traces["rows"];
  assert_eq!(rows[0]["scope"], "route trace");
  assert_eq!(rows[0]["captured"], 360);
  assert!(rows[0]["wall_s"].is_null());
  assert_eq!(rows[1]["scope"], "suffix replay");
  assert!(rows[1]["ratios"].is_null());
  assert!(rows[1]["output_tok_s"].is_null());
  assert_eq!(rows[2]["scope"], "device status");
  assert_eq!(rows[3]["status"], "unparsed");
  assert!(traces["summary"]["generation_s"].is_null());
  let reviewed = query(&tree.0, &["analyze", "coverage", "--view", "validation"], 0);
  assert_eq!(reviewed["summary"]["unclassified"], 2);
  assert_eq!(reviewed["summary"]["expanded"]["diagnostic"], 1);
  let mut legacy = sample;
  legacy["profile"] = json!("qwen4-hybrid-w8");
  legacy["backend"] = json!("llm-session");
  tree.write("evidence/head.generation.json", &legacy.to_string());
  proof(
    &tree,
    ".",
    "head",
    "2026-12-26T00:00:00Z",
    "2026-12-26T00:00:03Z",
  );
  let mixed = run();
  assert_eq!(mixed["rows"][0]["backend"], "mixed");
  assert_eq!(mixed["rows"][0]["status"], "diagnostic");
  assert!(mixed["rows"][0]["ratios"].is_null());
}

#[test]
fn ledger_rejects_mixed_compile_and_execution_despite_complete_timings() {
  let tree = Scratch::new("backend origins");
  let head = RESULTS_HEADER.trim_end();
  let row = "M\tSession\tW4A16\t2\t64\t2\t2\teos\t1\tsingle\t1\t2\t1\t1\tS\tA";
  tree.write(
    "runs.tsv",
    &format!(
      "{head}\tcompile_backend\texecution_backend\tratios\tttft_x\n\
     {row}\tspecferry\tllm-session\t99\t99\n"
    ),
  );
  let path = tree.0.join("runs.tsv");
  let result = query(&path, &["analyze", "performance"], 0);
  assert_eq!(result["rows"][0]["backend"], "mixed");
  assert!(result["rows"][0]["ratios"].is_null());
  assert!(result["rows"][0]["ttft_x"].is_null());
  let coverage = query(&path, &["analyze", "coverage"], 0);
  assert_eq!(coverage["summary"]["qualified"], 0);
  assert_eq!(coverage["summary"]["external_reference"], 0);
  assert_eq!(coverage["summary"]["diagnostic"], 1);
  let validate = query(&path, &["analyze", "coverage", "--view", "validation"], 0);
  assert_eq!(validate["summary"]["full"]["diagnostic"], 1);
  assert_eq!(validate["rows"][0]["local"], "not-tested");
  let segments = json!([{"backend":"Session"},{"backend":"specferry","timed":false}]);
  tree.write(
    "runs.tsv",
    &format!(
      "{head}\tcompile_backend\texecution_backend\tsegments\n{row}\tSession\tSession\t{segments}\n"
    ),
  );
  let trace = query(&path, &["analyze", "performance"], 0);
  assert_eq!(trace["rows"][0]["backend"], "mixed");
  assert_eq!(trace["rows"][0]["use"], "diagnostic");
}

#[test]
fn repeated_loads_in_one_process_do_not_double_count_its_lifetime() {
  let tree = Scratch::new("reload");
  tree.write("evidence/plan", "run\n");
  proof(
    &tree,
    ".",
    "run",
    "2026-12-26T00:00:00Z",
    "2026-12-26T00:00:10Z",
  );
  let sample = |index, id| {
    json!({
      "tag":"run","index":index,"load_id":id,"input":3,"output":1,"cap":1,"stop":"eos",
      "ids":[5],"wall_s":1.,"ttft_s":1.,"invalid":"","setup_s":2.,
    })
  };
  let text = format!("{}\n{}\n", sample(1, "first"), sample(2, "second"));
  tree.write("evidence/run.generation.jsonl", &text);
  let data = query(&tree.0, &["analyze", "performance"], 0);
  let summary = &data["summary"];
  assert_eq!(summary["loads"], 2);
  assert_eq!(summary["processes"], 1);
  assert_eq!(summary["supervised_s"], 10.);
  assert_eq!(summary["setup_s"], 4.);
  assert_eq!(summary["missing_reset"], 2);
  assert!(summary["reset_s"].is_null());
  assert!(data["rows"][0]["post_first_tok_s"].is_null());
}

#[test]
fn prefill_replay_preserves_controller_warning_and_layer_detail() {
  let tree = Scratch::new("local audit");
  tree.write("evidence/plan", "tail\n");
  tree.write("evidence/not-equal", "accuracy: tail 77 1-base\n");
  tree.write(
    "evidence/tail.metrics",
    "layers=4 prepare_s=1\nrequest=1 schedule=base rows=78\naudit_s=0.2\n\
     request=1 schedule=fit rows=78\n\
     layer=3 position=64 width=16 history_bytes=524288 history_us=2300\naudit_s=0.1\n\
     prompt=77 schedule=fit sample=1 prefill_us=100\n\
     prompt=77 schedule=base sample=1 prefill_us=200\n",
  );
  tree.write(
    "evidence/tail-report-1-base/comparison.json",
    &json!([{"tag":"tail","reference":"1-base","candidate":"1-fit","elements":5,
      "passed":true,"identical":false,"max_abs_error":0.0001}])
    .to_string(),
  );
  let report = query(&tree.0, &["analyze", "performance"], 0);
  let row = &report["rows"][1];
  assert_eq!(row["numerics"], "within-tolerance");
  assert_eq!(row["comparison_flagged"], true);
  assert_eq!(row["history"][0]["width"], 16);
  assert_eq!(row["history_us"], 2300);
  assert_eq!(row["status"], "diagnostic");
  assert_eq!(row["qualified"], false);
  assert!(row["ttft_s"].is_null());
}

#[test]
fn parse_both_row_replay_layouts() {
  let tree = Scratch::new("row replay");
  tree.write("evidence/plan", "first\nsecond\nstate\n");
  let sample = |repeat| {
    json!({
      "tag":"first","width":1,"repeat":repeat,"setup_s":4.,"prefill_s":1.,
      "append_s":0.06,"identical":true
    })
  };
  tree.write(
    "evidence/first.metrics",
    &format!("{}\n{}\n", sample(1), sample(2)),
  );
  tree.write(
    "evidence/second.metrics",
    "rows=64 valid=128 repeat=1 prefill_s=1.5 append_s=0.02 identical=false\n",
  );
  tree.write(
    "evidence/state.metrics",
    &json!({
      "variant":"m64-1","ref":"m64-0","pairs":7,"bytes":2555904,"fail":1
    })
    .to_string(),
  );
  let report = query(&tree.0, &["analyze", "performance"], 0);
  assert_eq!(report["total"], 4);
  assert_eq!(report["rows"][1]["scope"], "row replay");
  assert_eq!(report["rows"][1]["append_s"], 0.06);
  assert_eq!(report["rows"][2]["input"], 128);
  assert_eq!(report["rows"][2]["identical"], false);
  assert_eq!(report["rows"][3]["scope"], "state comparison");
  assert_eq!(report["rows"][3]["fail"], 1);
  assert!(report["rows"][3]["wall_s"].is_null());
  assert!(report["summary"]["generation_s"].is_null());
}

#[test]
fn archived_turnaround_uses_job_clocks_and_ignores_a_stored_ratio() {
  let tree = Scratch::new("archived turnaround");
  tree.write(
    "control/jobs",
    "nodes qualification\na1 qwen4\nb qwen4\njoined qwen4\n",
  );
  let sample = |index| {
    json!({
      "signature":[1,[5,9],"eos"],
      "keys":{"request":format!("{index}"),"input_tokens":"1","output_tokens":"2",
        "ttft_s":"0.1","wall_s":"0.2","stop_reason":"eos","reset_s":"0.01",
        "prepare_s":(index==1).then_some(0.3)}
    })
  };
  tree.write(
    "evidence/comparison.json",
    &json!({
      "separate":{"requests":[sample(1),sample(1)]},
      "group":{"requests":[sample(1),sample(2)]},"turnaround_ratio":99.
    })
    .to_string(),
  );
  for (job, start, end) in [
    ("a1", "1000", "2000"),
    ("b", "4000", "5000"),
    ("joined", "6000", "8000"),
  ] {
    for (k, v) in [
      ("status", "0"),
      ("pass", "ok"),
      ("release", "ok"),
      ("began", start),
      ("finished", end),
      ("command", "tool package prompts 2"),
    ] {
      tree.write(&format!("results/{job}/{k}"), v);
    }
  }
  let report = query(&tree.0, &["analyze", "performance"], 0);
  let summary = &report["summary"];
  assert_eq!(summary["by_arm"]["independent"]["elapsed_s"], 4.);
  assert_eq!(summary["by_arm"]["independent"]["supervised_s"], 2.);
  assert_eq!(summary["by_arm"]["grouped"]["elapsed_s"], 2.);
  assert_eq!(summary["by_arm"]["grouped"]["setup_s"], 0.3);
  assert_eq!(summary["loads"], 3);
  assert_eq!(summary["requests"], 4);
  assert_eq!(summary["elapsed_s"], 7.);
  assert!(summary["turnaround_ratio"].is_null());
}

#[test]
fn actual_turns_are_separate_from_forced_history_and_profiling() {
  let tree = Scratch::new("recorded conversation");
  tree.write("control/jobs", "pair grouped\n");
  tree.write("control/profile", "qwen4-w6");
  for (name, value) in [
    ("pass", "ok"),
    ("released", "ok"),
    ("status", "0"),
    ("deployment", "model"),
  ] {
    tree.write(&format!("results/pair/{name}"), value);
  }
  let sample = |index, scope| {
    json!({
      "index":index,"scope":scope,"input":4,"cap":2,"output":2,"conversation":"c","turn":index,
      "result":{"ids":[1,2],"stop_reason":"eos"},"ttft_s":1.,"wall_s":1.5,
      "post_first_tok_s":2.,"status":"measured"
    })
  };
  let mut fixed = sample(4, "turn");
  fixed["fixed_history"] = json!(true);
  let data = json!({
    "job":"pair","arm":"grouped","compile_backend":"specferry","execution_backend":"specferry",
    "released":true,"deployment":"model","elapsed_s":7.,
    "requests":[sample(1,"turn"),sample(2,"primed-replay"),sample(3,"profiling"),fixed],
    "turnaround_ratio":4.
  });
  tree.write("results/pair/accepted.json", &data.to_string());
  let report = query(&tree.0, &["analyze", "performance"], 0);
  assert_eq!(report["summary"]["requests"], 1);
  assert_eq!(report["summary"]["generation_s"], 1.5);
  assert!(report["summary"]["turnaround_ratio"].is_null());
  assert_eq!(report["rows"][0]["post_first_tok_s"], 2.);
  for i in 1..4 {
    assert_eq!(report["rows"][i]["use"], "diagnostic");
    assert!(report["rows"][i]["post_first_tok_s"].is_null());
  }
  let coverage = query(&tree.0, &["analyze", "coverage"], 0);
  assert_eq!(coverage["rows"][0]["requests"], 1);
  assert_eq!(coverage["summary"]["qualified"], 0);
}

#[test]
fn diagnostic_trace_selection_requires_a_unique_released_job() {
  let tree = Scratch::new("trace-selection");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  let base = ".cache/rk1828/trace";
  let write = |file: &str, text: &str| tree.write(&format!("{base}/{file}"), text);
  let run = |args: &[&str], code| query(&tree.0, args, code);
  write("evidence/plan", "first\nsecond\n");
  for name in ["first", "second"] {
    write(
      &format!("qualify/results/{name}/stdout.log"),
      "request=1 schedule=pipeline rows=64\n\
       stage_layer=0 position=0 valid=64 begin_us=0 end_us=1\n\
       stage_layer=8 position=0 valid=64 begin_us=1 end_us=2\n\
       stage_layer=16 position=0 valid=64 begin_us=2 end_us=3\n\
       stage_layer=24 position=0 valid=64 begin_us=3 end_us=4\n",
    );
  }
  proof(&tree, base, "first", "0", "1");
  run(
    &["manage", "queues", "--name", "seen", "--observe", base],
    0,
  );
  let args = [
    "analyze",
    "performance",
    "--view",
    "breakdown",
    "--in-queue",
    "seen",
  ];
  let one = run(&args, 0);
  assert_eq!(one["summary"]["job"], "first");
  assert_eq!(one["summary"]["qualified"], false);
  assert_eq!(one["rows"][0]["span_us"], 4);
  let summary = run(&["analyze", "performance", "--in-queue", "seen"], 0);
  assert_eq!(summary["total"], 0);
  assert!(summary["messages"]["warnings"]
    .to_string()
    .contains("--view breakdown"));
  let filter = [
    "manage",
    "queues",
    "--state",
    "idle,running",
    "--fields",
    "queue,issue",
  ];
  assert_eq!(run(&filter, 0)["total"], 0);
  run(&[&filter[..], &["--name", "seen", "--pause"]].concat(), 2);
  let wrong = run(&[&args[..], &["--tag", "wrong"]].concat(), 1);
  assert!(wrong["messages"]["errors"][0]
    .as_str()
    .unwrap()
    .contains("first"));
  proof(&tree, base, "second", "1", "2");
  let multiple = run(&args, 1);
  assert!(multiple["messages"]["errors"][0]
    .as_str()
    .unwrap()
    .contains("--tag second"));
  let chosen = run(&[&args[..], &["--tag", "first"]].concat(), 0);
  assert_eq!(chosen["summary"]["job"], "first");
  write("control/halt", "stop");
  run(&args, 1);
}

#[test]
fn experiment_writer_preserves_custom_data_and_rejects_bad_evidence() {
  let tree = Scratch::new("portable-report");
  let dir = tree.0.to_str().unwrap();
  let path = tree.0.join("trial.experiment.json");
  tree.write("sample.csv", "rows\n1\n");
  let mut sample = json!({
    "schema_version":1,"name":"trial","target":"np101-soc","scope":"generation",
    "execution":"completed","numerics":"passed","release":"verified",
    "compile_backend":"specferry","execution_backend":"llm-session",
    "input":12,"output":2,"cap":8,"metrics":{"wall_s":2,"ttft_s":1},
    "extensions":{"scheduler":{"wait_us":3},"qualified":true},"attachments":["sample.csv"]
  });
  let input = tree.0.join("sample.json");
  let save = |value: &Value, code| {
    tree.write("sample.json", &value.to_string());
    query(
      &tree.0,
      &[
        "manage",
        "reports",
        "--output",
        dir,
        "--from",
        input.to_str().unwrap(),
      ],
      code,
    )
  };
  for (field, bad) in [
    ("schema_version", json!(2)),
    ("name", json!("../escape")),
    ("release", json!(true)),
    ("metrics", json!({"wall_s":1,"ttft_s":2})),
    ("metrics", json!({"qualified":1})),
    ("attachments", json!(["../sample.csv"])),
    ("attachments", json!(["missing"])),
  ] {
    let mut invalid = sample.clone();
    invalid[field] = bad;
    save(&invalid, 1);
  }
  assert!(!path.exists());
  save(&sample, 0);
  sample["metrics"]["wall_s"] = json!(42);
  save(&sample, 1);
  let perf = query(
    &path,
    &["analyze", "performance", "--target", "np101-soc"],
    0,
  );
  let row = &perf["rows"][0];
  assert_eq!(row["extensions"]["scheduler"]["wait_us"], 3);
  assert_eq!(row["wall_s"], 2);
  assert_eq!(row["qualified"], false);
  assert_eq!(row["backend"], "mixed");
  assert_eq!(row["release"], "unverified");
  assert_eq!(row["reported_release"], "verified");
  assert_eq!(
    query(
      &path,
      &["analyze", "performance", "--target", "np101-ep"],
      0
    )["total"],
    0
  );
  query(&path, &["analyze", "coverage"], 1);
}

#[test]
fn experiment_queue_needs_independent_release_and_honors_failures() {
  let tree = Scratch::new("portable-queue");
  tree.write("Cargo.toml", "");
  tree.write("framework/inference/fixture", "");
  let base = ".cache/rk1828/observed";
  let write = |path: &str| tree.write(&format!("{base}/{path}"), "0\n");
  tree.write(&format!("{base}/evidence/plan"), "trial\n");
  for file in [
    "control/begin",
    "evidence/controller.log",
    "evidence/finished",
    "evidence/released",
    "qualify/results/trial/status",
    "qualify/results/trial/pass",
    "qualify/results/trial/release",
  ] {
    write(file);
  }
  let out = tree.0.join(base).join("evidence");
  let args = [
    "manage",
    "reports",
    "--name",
    "trial",
    "--target",
    "rk1828",
    "--scope",
    "prefill",
    "--execution",
    "completed",
    "--numerics",
    "passed",
    "--release",
    "verified",
    "--metric",
    "prefill_s=0.5",
    "--output",
    out.to_str().unwrap(),
  ];
  query(&tree.0, &[&args[..], &["--dry-run"]].concat(), 0);
  assert!(!out.join("trial.experiment.json").exists());
  query(
    &tree.0,
    &[&args[..], &["--metric", "prefill_s=1"]].concat(),
    1,
  );
  query(&tree.0, &args, 0);
  let queue = ["manage", "queues", "--name", "observed"];
  query(&tree.0, &[&queue[..], &["--observe", base]].concat(), 0);
  let status = || query(&tree.0, &queue, 0)["rows"][0].clone();
  assert_eq!(status()["done"], 0);
  write("qualify/results/trial/released");
  assert_eq!(status()["done"], 1);
  let perf = query(
    &tree.0,
    &["analyze", "performance", "--in-queue", "observed"],
    0,
  );
  assert_eq!(perf["rows"][0]["prefill_s"], 0.5);
  assert_eq!(perf["rows"][0]["use"], "diagnostic");
  tree.write(&format!("{base}/evidence/not-equal"), "accuracy: trial\n");
  assert_eq!(status()["failed"], 1);
  write("qualify/results/trial/halt");
  assert_eq!(status()["state"], "safety-stop");
}
