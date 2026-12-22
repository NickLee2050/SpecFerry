use super::*;

fn sample() -> Value {
  json!({"model":"Gemma4-12B","backend":"Session","precision":"W4A16","capacity":"80",
    "input":64,"prompt_ids":"1 ".repeat(64),"limit":16,"output":2,"stop":"eos","ids":"1 2",
    "valid":true,"repeat":"1","tag":"test","ttft_s":"1","wall_s":1.5,
    "output_tok_s":"1.333333","decode_tok_s":2})
}

#[test]
fn workload_scope_and_priority() -> Result<()> {
  assert!(admits(896, 128) && admits(193, 64) && admits(384, 16));
  assert!(!admits(896, 6) && !admits(193, 16) && !admits(384, 64));
  let mut rows = vec![sample(); 3];
  for (i, row) in rows.iter_mut().enumerate() {
    row["index"] = json!(i)
  }
  assert!(summarize(&rows, "native", "G").is_err());
  assert_eq!(summarize(&rows, "screen", "G")?["scope"], "repeated");
  rows[1]["repeat"] = json!(1);
  rows[1]["index"] = json!(0);
  assert!(summarize(&rows, "screen", "G").is_err());
  rows[1]["precision"] = json!("W6A16");
  rows[1]["repeat"] = json!(2);
  assert!(summarize(&rows, "screen", "G").is_err());
  let mut row = sample();
  row["model"] = json!("Gemma4-14B-A4B");
  row["backend"] = json!("SpecFerry");
  let mut old = summarize(&[row], "M1", "G")?;
  assert_eq!(old["scope"], "diagnostic");
  old["scope"] = json!("repeated");
  let mut new = old.clone();
  new["path"] = json!("paired-compact-joined");
  assert!(priority(&new)? > priority(&old)?);
  new["cap"] = json!(6);
  assert!(priority(&new)? < priority(&old)?);
  Ok(())
}

#[test]
fn release_and_matched_screens() -> Result<()> {
  let root = std::env::temp_dir().join(format!("specferry-merge-{}", std::process::id()));
  fs::create_dir(&root)?;
  let fixtures = std::slice::from_ref(&root);
  fs::write(root.join("g4-64.ids"), "1 ".repeat(64))?;
  for (k, v) in [
    ("capacity", json!(79)),
    ("output", json!(1)),
    ("decode_tok_s", json!(1.333)),
    ("prompt_ids", json!("2 ".repeat(64))),
  ] {
    let mut bad = sample();
    bad[k] = v;
    assert!(validate(&bad, fixtures).is_err())
  }
  let arm = json!({"source":"G/test","cards":2,"policy":"greedy","samples":[sample()]});
  let mut pair = json!({"spec":arm,"session":arm});
  pair["spec"]["samples"][0]["backend"] = json!("SpecFerry");
  let right = &mut pair["session"]["samples"][0];
  right["ttft_s"] = json!(0.25);
  right["wall_s"] = json!(0.5);
  right["output_tok_s"] = json!(4);
  right["decode_tok_s"] = json!(4);
  let (_, values) = matched(&pair, fixtures)?;
  assert_eq!(&values[values.len() - 3..], ["4.0000", "3.0000", "2.0000"]);
  for name in ["spec", "session"] {
    let row = &mut pair[name]["samples"][0];
    row["output"] = json!(1);
    row["ids"] = json!("1");
    row["output_tok_s"] = json!(1. / number(row, "wall_s")?);
  }
  assert_eq!(matched(&pair, fixtures)?.1.last().unwrap(), "");
  pair["session"]["policy"] = json!("sample");
  assert!(matched(&pair, fixtures).is_err());

  let evidence = root.join("evidence");
  fs::create_dir(&evidence)?;
  let run = root.join("results/test");
  fs::create_dir_all(&run)?;
  for (name, data) in [("command", "session"), ("pass", "ok"), ("status", "0")] {
    fs::write(run.join(name), data)?
  }
  fs::write(evidence.join("samples.jsonl"), format!("{}\n{{", sample()))?;
  let expected = summarize(&[sample()], "native", "E")?;
  let mut rows = [expected.clone()];
  rows[0]["cap"] = json!("");
  let mut issues = Issues::new();
  let tasks = evidence.join("tasks.tsv");
  for state in ["running", "observed", "released", "repeat", "halt"] {
    if state == "released" || state == "halt" {
      fs::write(run.join(state), "")?
    }
    let event = if state == "running" {
      state
    } else {
      "observed"
    };
    fs::write(
      &tasks,
      format!("t\ttest\t{event}\t1\nt\tlater\tdecode-deferred\t80\n"),
    )?;
    issues.clear();
    update(
      &root,
      "E",
      fixtures,
      &mut rows,
      &mut issues,
      &mut Report::new(&[]),
    )?;
    assert_eq!(
      issues.len(),
      1 + usize::from(state == "observed" || state == "halt")
    );
    assert_eq!(
      rows[0] == expected,
      !matches!(state, "running" | "observed")
    );
  }
  fs::remove_dir_all(root)?;
  Ok(())
}
