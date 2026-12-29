//! Timing and admission decisions live in the CLI. Logged results stay
//! provisional until the synchronous supervisor has exited and released the cards.
use super::{ids, Observation, Plan};
use crate::{
  bench::{
    decision::{self, Action},
    schedule::{results, Launch, Profile, Request},
  },
  common::storage,
};
use serde_json::{json, Value};
use specferry_inference::requests::channel::{Channel, Completed, Step};
use std::{
  fs::{self, OpenOptions},
  io::{Error, Result, Write},
  os::{fd::OwnedFd, unix::net::UnixStream},
  path::Path,
  process::{Command, ExitStatus, Stdio},
  time::{Duration, Instant},
};

struct Executed {
  row: Request,
  step: Step,
  done: Completed,
  decision: Value,
}

#[derive(Default)]
pub(in crate::bench::schedule) struct Batch {
  ran: Vec<Executed>,
  skipped: Vec<Value>,
}

fn permit(root: &Path, dir: &Path) -> Result<()> {
  for p in [
    root.join("control/halt"),
    root.join("control/pause"),
    dir.join("halt"),
    dir.join("monitor/halt"),
    dir.join("monitor/control/halt"),
    dir.join("monitor/control/stop"),
  ] {
    if p.try_exists()? {
      return Err(Error::other("Live execution stopped"));
    }
  }
  Ok(())
}

impl Plan {
  pub(in crate::bench::schedule) fn start(
    &self,
    mut command: Command,
    root: &Path,
    dir: &Path,
    job: &Launch,
    attempt: usize,
  ) -> Result<(ExitStatus, Batch)> {
    let (local, peer) = UnixStream::pair()?;
    command.stdin(Stdio::from(OwnedFd::from(peer)));
    let start = Instant::now();
    let mut child = command.spawn()?;
    // Drop all parent copies of the peer before waiting for the runner.
    drop(command);
    let mut channel = Channel::new(local);
    let result = self.exchange(&mut channel, root, dir, job, attempt, start);
    drop(channel);
    let status = child.wait()?;
    Ok((status, result?))
  }

  fn exchange(
    &self,
    channel: &mut Channel,
    root: &Path,
    dir: &Path,
    job: &Launch,
    attempt: usize,
    start: Instant,
  ) -> Result<Batch> {
    let total = Duration::from_secs((self.budget_s - 65).into());
    channel.timeout(total)?;
    let time = channel.wait_ready()?;
    let deadline = (start + total).min(Instant::now() + time.min(total));
    let mut batch = Batch::default();
    let mut observations = self.rates.clone();
    let mut answers = vec![];
    let mut conversation = None;
    let mut ending = false;
    let mut skip = |row: &Request, reason: &str| {
      batch.skipped.push(json!({"tag":row.tag,"reason":reason}));
    };
    for (i, (row, slot)) in job.rows.iter().zip(&self.requests).enumerate() {
      permit(root, dir)?;
      let sequence = i + 1;
      if ending {
        skip(row, "operator-finish");
        continue;
      }
      let input = if slot.turn > 1 {
        if conversation != Some(&slot.conversation) || answers.len() + 1 != slot.turn {
          skip(row, "prior-turn-unavailable");
          continue;
        }
        match self.scripts[&slot.conversation].prompt(self.tokenizer.as_ref().unwrap(), &answers) {
          Ok(tokens) => tokens,
          Err(e) => {
            skip(row, &format!("Cannot render prior answer: {e}"));
            continue;
          }
        }
      } else {
        answers.clear();
        conversation = slot.dialogue.as_ref().map(|_| &slot.conversation);
        slot.ids.clone()
      };
      let remaining = deadline.saturating_duration_since(Instant::now());
      let mut offer = slot.options(
        &observations,
        self.decode_s,
        input.len(),
        Some(remaining.as_secs_f64()),
      );
      offer["decision"] = json!(sequence);
      offer["attempt"] = json!(attempt);
      offer["deployment"] = json!(self.deployment);
      let wait = if offer["suggested_cap"].is_null() {
        Duration::ZERO
      } else {
        Duration::from_secs(u64::from(slot.wait_seconds))
      };
      let (action, mut choice) = decision::choose(root, offer, wait)?;
      let cap = match action {
        Action::Run(cap) => cap,
        Action::Skip => {
          skip(row, "no-cap-selected");
          continue;
        }
        Action::Finish => {
          ending = true;
          skip(row, "operator-finish");
          continue;
        }
      };
      permit(root, dir)?;
      let remaining = deadline.saturating_duration_since(Instant::now());
      if remaining.as_secs_f64() < slot.reserve(&observations, cap) {
        decision::transition(root, &mut choice, "expired")?;
        skip(row, "time-reserve");
        continue;
      }
      let step = Step {
        slot: sequence,
        cap: cap as usize,
        mode: slot.history.clone(),
        prime: slot.prime,
        trace: slot.trace,
        snapshot: slot.snapshot,
        input,
      };
      channel.timeout(remaining)?;
      channel.send(&step)?;
      let done = channel.receive(&step)?;
      let valid = super::valid_answer(&done.ids, &done.stop, step.cap);
      decision::transition(root, &mut choice, "executed")?;
      if slot.turn > 0 && valid {
        answers.push(done.ids.clone());
      }
      if valid
        && !slot.trace
        && slot.prime == 0
        && done.singles == 0
        && done.reused == 0
        && done.ids.len() > 1
      {
        if let Some(rate) =
          specferry_inference::metrics::decode_rate(done.ids.len(), done.first, done.wall)
        {
          observations.push(Observation {
            count: done.ids.len(),
            rate,
            source: json!({"provisional":true,"slot":sequence,"tag":row.tag}),
          });
        }
      }
      let actual = Request {
        cap,
        ids: ids(&step.input),
        ..row.clone()
      };
      batch.ran.push(Executed {
        row: actual,
        step,
        done,
        decision: choice,
      });
    }
    channel.finish()?;
    storage::atomic(
      &dir.join("skipped.json"),
      &serde_json::to_vec(&batch.skipped)?,
    )?;
    Ok(batch)
  }

  pub(in crate::bench::schedule) fn verify(
    &self,
    dir: &Path,
    job: &Launch,
    batch: Batch,
  ) -> Result<(Vec<Value>, usize)> {
    if batch.ran.is_empty() {
      return Ok((vec![], batch.skipped.len()));
    }
    let rows: Vec<_> = batch.ran.iter().map(|e| e.row.clone()).collect();
    let actual = Launch {
      name: job.name.clone(),
      seconds: job.seconds,
      arm: job.arm,
      rows: &rows,
    };
    let samples = results::validate(
      if self.m64_pipeline {
        Profile::Qwen35Pipeline
      } else {
        Profile::Qwen35Rows
      },
      &actual,
      &fs::read_to_string(dir.join("stdout.log"))?,
    )?;
    let mut records = Vec::new();
    for (entry, sample) in batch.ran.into_iter().zip(samples) {
      let d = entry.done;
      let mut v = sample.record;
      let same_time = |key: &str, t: f64| v[key].as_f64().is_some_and(|val| (val - t).abs() < 1e-6);
      if sample.signature["ids"] != json!(d.ids)
        || sample.signature["stop_reason"] != d.stop
        || v["slot"] != d.slot
        || v["reused_tokens"] != d.reused
        || v["single_rows"] != d.singles
        || !same_time("ttft_s", d.first)
        || !same_time("wall_s", d.wall)
        || v["new_prefill_tokens"] != entry.step.input.len() - d.reused
        || v["committed_rows"] != entry.step.input.len() + d.ids.len() - 1
        || v["fixed_history"] != (entry.step.prime > 0)
        || v["history_trace"] != if entry.step.trace { "on" } else { "off" }
      {
        return Err(Error::other(
          "Completed request and measured records differ",
        ));
      }
      let slot = &self.requests[d.slot - 1];
      v["scope"] = json!(if slot.prime > 0 {
        "primed-replay"
      } else if slot.trace {
        "profiling"
      } else if slot.turn > 0 {
        "turn"
      } else {
        "generation"
      });
      v["answer_valid"] = json!(super::valid_answer(&d.ids, &d.stop, entry.step.cap));
      v["status"] = json!(
        if slot.prime > 0 || slot.trace || v["answer_valid"] == false {
          "diagnostic"
        } else {
          "measured"
        }
      );
      v["history_mode"] = json!(slot.history);
      v["input_ids"] = json!(entry.step.input);
      v["policy"] = json!("greedy");
      v["primed_tokens"] = json!(slot.prime);
      v["snapshot"] = json!(slot.snapshot);
      if slot.turn > 0 {
        v["conversation"] = json!(slot.conversation);
        v["turn"] = json!(slot.turn);
        let data = json!({"input_ids":entry.step.input,"ids":d.ids,"cap":entry.step.cap,
          "stop":d.stop,"ttft_s":v["ttft_s"],"first_decode_s":v["second_token_wait_s"],
          "wall_s":v["wall_s"],"reused_tokens":v["reused_tokens"],
          "new_prefill_tokens":v["new_prefill_tokens"],"padded_rows":v["padded_rows"],
          "width":v["width"]});
        let path = dir.join(format!("{}.answers.jsonl", slot.conversation));
        let mut file = OpenOptions::new().append(true).create(true).open(path)?;
        writeln!(file, "{data}")?;
      }
      let mut choice = entry.decision;
      choice["state"] = json!("verified");
      v["decision"] = choice;
      records.push(v);
    }
    Ok((records, batch.skipped.len()))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::bench::schedule::{order::Dispatch, Schedule};
  use std::os::unix::net::UnixStream;
  use std::thread;

  const SEED: &str = r#"deployment="source"
budget_s=500
[[requests]]
tag="first"
cap=6
ids=[110]
prefill_seconds=5
[[requests]]
tag="follow"
cap=256
caps=[64,128,256]
ids=[130]
prefill_seconds=10
"#;

  fn fixture(name: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!(
      "sf-steps-{name}-{}-{}",
      std::process::id(),
      time::OffsetDateTime::now_utc().unix_timestamp_nanos()
    ));
    fs::create_dir(&root).unwrap();
    for dir in ["control", "evidence", "output"] {
      fs::create_dir(root.join(dir)).unwrap();
    }
    root
  }

  #[test]
  fn registered_plan_uses_checkout_paths_for_inputs_and_preview() {
    let root = fixture("checkout");
    let config = Schedule::new("qwen35-9b-w4-c2048", "grouped").unwrap();
    let plan = format!("released=['evidence/accepted.json']\n{SEED}");
    let text = format!("tokenizer='tokens'\n{plan}\ndialogue='turn.toml'\n");
    let inputs = super::super::input_files(&text, "source", &root).unwrap();
    let bound = super::super::parse_file(&text, &root).unwrap();
    assert_eq!(bound.tokenizer, Some(root.join("tokens")));
    assert_eq!(bound.requests[1].dialogue, Some(root.join("turn.toml")));
    assert_eq!(bound.released, [root.join("evidence/accepted.json")]);
    assert_eq!(
      inputs,
      [
        root.join("evidence/accepted.json"),
        root.join("tokens/chat_template.jinja"),
        root.join("tokens/tokenizer.json"),
        root.join("turn.toml"),
      ]
    );
    // A readable but invalid record distinguishes the selected checkout from a missing file.
    fs::write(&inputs[0], "{}").unwrap();
    let err = config.run_text(&root, &plan).err().unwrap();
    assert!(err.contains("matching, released"), "{err}");
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn m64_always_uses_channel_and_requires_grouped_plan() {
    let profile = "qwen35-9b-w4-c2048-m64";
    let root = fixture("m64");
    let input = root.join("plan.toml");
    fs::write(&input, SEED).unwrap();
    let config = Schedule::new(profile, "grouped").unwrap();
    let preview = config.run(&input).unwrap();
    assert_eq!(preview.summary["execution"]["resident"], json!([1, 64]));
    assert_eq!(preview.summary["execution"]["loads"], 1);
    assert_eq!(preview.summary["decisions"][0]["mode"], "request-boundary");
    assert!(Schedule::new(profile, "independent")
      .unwrap()
      .run(&input)
      .is_err());
    fs::write(
      &input,
      "tag\tkind\tcap\tseconds\tids\na\trequest\t2\t300\t1 2 3",
    )
    .unwrap();
    assert!(config.run(&input).is_err());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn exchange_uses_one_process_and_keeps_the_time_limit() {
    for (answer, seconds, expect) in [(6, 120, Some(128)), (1, 120, None), (6, 1, None)] {
      let root = fixture("rate");
      let _lock = Dispatch::open(&root, [("one", "grouped")].into_iter()).unwrap();
      let config = Schedule::new("qwen35-9b-w4-c2048", "grouped").unwrap();
      let plan = Plan::parse(SEED, &config, &root).unwrap().unwrap();
      let rows = plan.requests().unwrap();
      let job = Launch {
        name: "one".into(),
        seconds: 500,
        arm: "grouped",
        rows: &rows,
      };
      let (to, from) = UnixStream::pair().unwrap();
      let worker = thread::spawn(move || {
        let mut worker = Channel::new(from);
        worker.ready(Duration::from_secs(seconds)).unwrap();
        let mut caps = vec![];
        while let Some(r) = worker.next_step().unwrap() {
          let first = r.slot == 1;
          let n = if first { answer } else { 2 };
          worker
            .completed(&Completed {
              slot: r.slot,
              stop: if n == r.cap { "max_new_tokens" } else { "eos" }.into(),
              first: 1.,
              wall: 1. + (n - 1) as f64 / 2.,
              reused: 0,
              singles: 0,
              ids: if n == r.cap {
                vec![45; n]
              } else {
                let mut ids = vec![45; n];
                ids[n - 1] = 248046;
                ids
              },
            })
            .unwrap();
          caps.push(r.cap);
        }
        caps
      });
      let result = plan
        .exchange(
          &mut Channel::new(to),
          &root,
          &root.join("output"),
          &job,
          1,
          Instant::now(),
        )
        .unwrap();
      let caps = worker.join().unwrap();
      assert_eq!(caps.get(1).copied(), expect);
      assert_eq!(result.skipped.len() + caps.len(), 2);
      assert_eq!(caps.first().is_none(), seconds == 1);
      assert!(!root.join("output/accepted.json").exists());
      fs::remove_dir_all(&root).unwrap();
    }
  }

  #[test]
  fn external_commands_belong_to_one_live_attempt() {
    let root = fixture("live");
    let guard = Dispatch::open(&root, [("one", "grouped")].into_iter()).unwrap();
    let window = json!({"attempt":2,"decision":7,"state":"waiting","selection":"external",
      "eligible":[32,128],"deadline_ms":u64::MAX});
    storage::atomic(
      &root.join("control/decision.json"),
      &serde_json::to_vec(&window).unwrap(),
    )
    .unwrap();
    let send = |a, i, n| decision::submit(&root, a, i, "choose", Some(n));
    assert!(send(1, 7, 32).is_err());
    assert!(send(2, 6, 32).is_err());
    assert!(send(2, 7, 256).is_err());
    let result = send(2, 7, 32).unwrap();
    assert_eq!(result["state"], "received");
    assert_eq!(send(2, 7, 32).unwrap(), result);
    assert!(send(2, 7, 128).is_err());
    fs::write(root.join("control/halt"), "fault").unwrap();
    assert!(send(2, 7, 32).is_err());
    fs::remove_file(root.join("control/halt")).unwrap();
    drop(guard);
    assert!(send(2, 7, 32).is_err());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn plan_limits_reject_a_wrong_deployment_and_bad_slots() {
    let config = Schedule::new("qwen35-9b-w4-c2048", "grouped").unwrap();
    for text in [
      SEED.replace("cap=256", "cap=128"),
      SEED.replace("ids=[110]", "ids=[248320]"),
      SEED.replace("tag=\"first\"", "tag=\"follow\""),
      SEED.replace("budget_s=500", "budget_s=950"),
      SEED.replace("ids=[110]", "ids=[110]\nwait_seconds=10"),
    ] {
      assert!(
        Plan::parse(&text, &config, Path::new("")).is_err(),
        "{text}"
      );
    }
    let wrong = Schedule::new("qwen35-9b-w4", "grouped").unwrap();
    assert!(Plan::parse(SEED, &wrong, Path::new("")).is_err());
    assert!(super::super::input_files(SEED, "other", Path::new("")).is_err());
  }
}
