//! One bounded, declared set of requests. A plan may refer to released
//! evidence, never to a live file from a different process.
mod live;
use super::{Mode, Profile, Request, Schedule};
use crate::{
  bench::metrics::{estimate_cap, Observation},
  common::Query,
  experiments::provenance,
  workflow::{
    error, identifier,
    requests::{Dialogue, TextTokenizer},
  },
};
use serde::Deserialize;
use serde_json::{json, Value};
use specferry_inference::text::QWEN35_9B;
use std::{
  collections::HashSet,
  fs,
  path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
  deployment: String,
  pub(super) budget_s: u32,
  #[serde(default = "default_preparation")]
  preparation_s: u32,
  #[serde(default = "default_decode")]
  decode_s: f64,
  #[serde(default)]
  released: Vec<PathBuf>,
  tokenizer: Option<PathBuf>,
  #[serde(skip)]
  codec: Option<Box<TextTokenizer>>,
  requests: Vec<Slot>,
  #[serde(skip)]
  m64_pipeline: bool,
  #[serde(skip)]
  rates: Vec<Observation>,
  #[serde(skip)]
  scripts: std::collections::HashMap<String, Dialogue>,
}

fn default_decode() -> f64 {
  60.
}
fn default_preparation() -> u32 {
  220
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Slot {
  tag: String,
  cap: u32,
  caps: Vec<u32>,
  selection: String,
  wait_seconds: u32,
  on_timeout: String,
  prefill_seconds: u32,
  ids: Vec<u32>,
  dialogue: Option<PathBuf>,
  conversation: String,
  turn: usize,
  history: String,
  prime: usize,
  trace: bool,
  snapshot: bool,
  #[serde(skip)]
  forecast_input: usize,
}

fn parse_file(text: &str, root: &Path) -> Query<Plan> {
  let mut plan: Plan =
    toml::from_str(text).map_err(|e| format!("Invalid request plan: {}", e.message()))?;
  for path in plan.released.iter_mut().chain(&mut plan.tokenizer).chain(
    plan
      .requests
      .iter_mut()
      .filter_map(|slot| slot.dialogue.as_mut()),
  ) {
    *path = root.join(&*path);
  }
  Ok(plan)
}

pub(crate) fn input_files(text: &str, deployment: &str, root: &Path) -> Query<Vec<PathBuf>> {
  if !is_plan(text) {
    return Ok(Vec::new());
  }
  let p = parse_file(text, root)?;
  if p.deployment != deployment {
    return Err("Plan deployment differs from the artifact".into());
  }
  let mut files = p.released;
  if let Some(path) = p.tokenizer {
    files.push(path.join("tokenizer.json"));
    files.push(path.join("chat_template.jinja"));
  }
  files.extend(p.requests.into_iter().filter_map(|r| r.dialogue));
  files.sort();
  files.dedup();
  Ok(files)
}

fn is_plan(text: &str) -> bool {
  !text.starts_with("tag\t") && text.lines().any(|l| l.trim() == "[[requests]]")
}

impl Plan {
  pub(super) fn parse(text: &str, config: &Schedule, root: &Path) -> Query<Option<Self>> {
    if !is_plan(text) {
      return Ok(None);
    }
    if !matches!(
      config.profile,
      Profile::Qwen35Rows | Profile::Qwen35Pipeline
    ) || config.mode != Mode::Grouped
    {
      return Err("Live plans require a grouped Qwen3.5-9B W4 C2048 profile".into());
    }
    let mut p = parse_file(text, root)?;
    p.m64_pipeline = config.profile == Profile::Qwen35Pipeline;
    identifier(&p.deployment)?;
    if config
      .expected_deployment
      .as_ref()
      .is_some_and(|s| s != &p.deployment)
      || p.budget_s > config.budget.get()
      || p.budget_s < 300
      || p.budget_s > 900
      || p.preparation_s.saturating_add(65) >= p.budget_s
      || p.preparation_s == 0
      || config.max_group.is_some_and(|m| p.requests.len() > m.get())
      || !(1..=64).contains(&p.requests.len())
      || !p.decode_s.is_finite()
      || p.decode_s <= 0.
      || p.decode_s > 60.
    {
      return Err("Check deployment, 1-64 slots, 300-900 s group budget and <=60 s Decode".into());
    }
    let mut names = HashSet::new();
    let mut conversations = HashSet::new();
    let mut last = None;
    let mut declared = vec![];
    let mut prior_caps = 0;
    let mut reserved = 0;
    for r in &mut p.requests {
      r.validate()?;
      if !names.insert(r.tag.clone()) {
        return Err("Duplicate request tag".into());
      }
      if let Some(path) = &r.dialogue {
        let tok = p
          .tokenizer
          .as_ref()
          .ok_or("Set tokenizer for conversations")?;
        identifier(&r.conversation)?;
        if r.turn == 1 {
          if !conversations.insert(r.conversation.clone()) || r.history != "reset" {
            return Err("Start each new conversation once with reset".into());
          }
          let script = Dialogue::read(path)?;
          if p.codec.is_none() {
            p.codec = Some(Box::new(TextTokenizer::load(tok)?));
          }
          let (prompt, costs) = script.preview(p.codec.as_deref().unwrap())?;
          declared = costs;
          prior_caps = 0;
          p.scripts.insert(r.conversation.clone(), script);
          last = Some((r.conversation.clone(), path.clone(), r.turn, prompt));
        } else {
          let Some((name, script, n, _)) = &mut last else {
            return Err("No prior turn".into());
          };
          if r.conversation != *name || path != script || *n + 1 != r.turn || r.history == "reset" {
            return Err("Dialogue turns must be consecutive in one conversation".into());
          }
          *n = r.turn;
        }
        if !r.ids.is_empty() || r.prime != 0 {
          return Err("Dialogue inputs come from the template".into());
        }
        let (base, max) = declared
          .get(r.turn - 1)
          .copied()
          .ok_or("Missing dialogue turn")?;
        if max < r.cap as usize {
          return Err(format!("{} exceeds its dialogue turn limit", r.tag));
        }
        r.forecast_input = base + prior_caps;
        prior_caps += r.cap as usize;
        if base + prior_caps > 2048 {
          return Err(format!("{} exceeds C2048 with prior turn budgets", r.tag));
        }
        // The runner reserves each slot against the first prompt. Only the
        // controller can replace a continuation with the actual next template.
        r.ids = last.as_ref().unwrap().3.clone();
      } else {
        last = None;
        r.forecast_input = r.ids.len();
        if r.turn != 0
          || !r.conversation.is_empty()
          || (r.history == "reset") != (r.prime == 0)
          || r.prime >= r.ids.len()
        {
          return Err("Independent inputs reset, fixed replay requires a strict prefix".into());
        }
      }
      if r.ids.is_empty()
        || r.ids.iter().any(|v| *v >= QWEN35_9B.vocabulary)
        || r.ids.len() + r.cap as usize > 2048
      {
        return Err(format!(
          "Invalid Qwen input or C2048 overflow for {}",
          r.tag
        ));
      }
      reserved += r.wait_seconds;
    }
    if reserved + p.preparation_s + 65 >= p.budget_s {
      return Err("Wait windows consume the release reserve".into());
    }
    for file in &p.released {
      p.rates
        .extend(approved(file, &p.deployment, config.profile)?);
    }
    Ok(Some(p))
  }

  pub(super) fn requests(&self) -> Query<Vec<Request>> {
    Ok(
      self
        .requests
        .iter()
        .enumerate()
        .map(|(i, r)| Request {
          tag: r.tag.clone(),
          ids: ids(&r.ids),
          cap: r.cap,
          ordinal: i + 1,
          seconds: r.prefill_seconds,
          seed: false,
          screen: false,
          replay_case: None,
        })
        .collect(),
    )
  }

  pub(super) fn preview(&self) -> Vec<Value> {
    let channel = self.needs_channel();
    self
      .requests
      .iter()
      .map(|r| {
        let mut detail = r.options(&self.rates, self.decode_s, r.forecast_input, None);
        detail["mode"] = json!(if r.turn > 1 {
          "template-after-answer"
        } else if channel {
          "request-boundary"
        } else {
          "preplanned"
        });
        detail["estimated_input"] = json!(r.turn > 1);
        detail["reserve_s"] = json!(r.prefill_seconds);
        detail
      })
      .collect()
  }

  fn capacity_s(&self) -> f64 {
    f64::from(self.budget_s - self.preparation_s - 65)
  }

  pub(super) fn available(&self) -> bool {
    self.requests.iter().any(|r| {
      r.options(
        &self.rates,
        self.decode_s,
        r.forecast_input,
        Some(self.capacity_s()),
      )["suggested_cap"]
        .is_number()
    })
  }

  pub(super) fn needs_channel(&self) -> bool {
    if self.m64_pipeline {
      return true;
    }
    let mut left = self.capacity_s();
    for r in &self.requests {
      if r.dialogue.is_some() || r.prime != 0 || r.trace || r.snapshot || r.selection == "external"
      {
        return true;
      }
      let offers = r.options(&self.rates, self.decode_s, r.forecast_input, None);
      let Some(n) = offers["suggested_cap"].as_u64() else {
        return true;
      };
      left -= r.reserve(&self.rates, n as u32);
      if left < 0. {
        return true;
      }
    }
    false
  }

  pub(super) fn fixed_caps(&self) -> Vec<u32> {
    self
      .requests
      .iter()
      .map(|r| {
        r.options(&self.rates, self.decode_s, r.forecast_input, None)["suggested_cap"]
          .as_u64()
          .expect("qualified static plan") as u32
      })
      .collect()
  }
}

fn ids(tokens: &[u32]) -> String {
  tokens
    .iter()
    .map(u32::to_string)
    .collect::<Vec<_>>()
    .join(" ")
}

impl Slot {
  fn validate(&mut self) -> Query<()> {
    identifier(&self.tag)?;
    if self.caps.is_empty() {
      self.caps.push(self.cap);
    }
    self.caps.sort_unstable();
    if self.selection.is_empty() {
      self.selection = "auto".into();
    }
    if self.on_timeout.is_empty() {
      self.on_timeout = "skip".into();
    }
    if self.history.is_empty() {
      self.history = "reset".into();
    }
    if !(1..=1024).contains(&self.cap)
      || self.caps[0] == 0
      || *self.caps.last().unwrap() > self.cap
      || self.caps.windows(2).any(|w| w[0] == w[1])
      || !matches!(self.selection.as_str(), "auto" | "external")
      || !matches!(self.history.as_str(), "reset" | "retain" | "recompute")
      || !matches!(self.on_timeout.as_str(), "skip" | "auto")
      || (self.selection == "external") != (self.wait_seconds > 0)
      || self.wait_seconds > 120
      || !(1..=600).contains(&self.prefill_seconds)
    {
      return Err(format!(
        "Invalid caps, selection, reserve or history for {}",
        self.tag
      ));
    }
    Ok(())
  }

  fn reserve(&self, rates: &[Observation], cap: u32) -> f64 {
    let decode = estimate_cap(cap as usize, rates).map_or(f64::from(cap), |(t, _)| t * 1.25);
    f64::from(self.prefill_seconds) + decode
  }

  fn options(
    &self,
    rates: &[Observation],
    limit: f64,
    len: usize,
    remaining: Option<f64>,
  ) -> Value {
    let mut eligible = Vec::new();
    let mut checks = Vec::new();
    for &cap in &self.caps {
      let best = estimate_cap(cap as usize, rates);
      let estimate = best.map(|(seconds, _)| seconds);
      let enough =
        remaining.is_none_or(|r| r >= self.reserve(rates, cap) + f64::from(self.wait_seconds));
      let reason = if len + cap as usize > 2048 {
        "capacity"
      } else if cap > 8 && best.is_none() {
        "needs-shorter-generation"
      } else if cap > 8 && estimate.is_some_and(|s| s > limit) {
        "decode-budget"
      } else if !enough {
        "time-reserve"
      } else {
        eligible.push(cap);
        "eligible"
      };
      checks.push(json!({"cap":cap,"forecast_s":estimate,"reason":reason,
        "source":best.map(|(_,s)|s),"input":len}));
    }
    json!({"tag":self.tag,"selection":self.selection,"on_timeout":self.on_timeout,
      "suggested_cap":eligible.last(),"eligible":eligible,"candidates":checks,
      "decode_limit_s":limit, "remaining_s":remaining})
  }
}

pub(super) fn valid_answer(ids: &[u32], stop: &str, cap: usize) -> bool {
  let words = match (ids.split_last(), stop) {
    (Some((248044 | 248046, body)), "eos") => body,
    (Some(_), "max_new_tokens") if ids.len() == cap => ids,
    _ => return false,
  };
  ids.len() <= cap && !words.is_empty() && words.iter().all(|id| *id < 248044)
}

fn approved(file: &Path, deployment: &str, profile: Profile) -> Query<Vec<Observation>> {
  let dir = file.parent().ok_or("Missing supervised result directory")?;
  let payload: Value = serde_json::from_slice(&fs::read(file).map_err(error)?).map_err(error)?;
  if file.file_name().is_none_or(|n| n != "accepted.json")
    || payload["deployment"] != deployment
    || payload["profile"] != profile.name()
    || payload["backend"] != "specferry"
    || payload["compile_backend"] != "specferry"
    || payload["execution_backend"] != "specferry"
    || payload["released"] != true
    || fs::read_to_string(dir.join("deployment"))
      .map_err(error)?
      .trim()
      != deployment
    || !dir.join("pass").is_file()
    || !dir.join("released").is_file()
    || fs::read_to_string(dir.join("status"))
      .map_err(error)?
      .trim()
      != "0"
    || dir.join("halt").try_exists().map_err(error)?
  {
    return Err("Require a matching, released, pure SpecFerry load".into());
  }
  crate::platform::rk1828::release::monitor(dir).map_err(error)?;
  let mut results = vec![];
  for r in payload["requests"].as_array().ok_or("Missing requests")? {
    let output: Vec<u32> = serde_json::from_value(r["result"]["ids"].clone()).map_err(error)?;
    if r["passed"] == false
      || r["timing_valid"] == false
      || r["traced"] == true
      || r["replay"] == true
      || r["fixed_history"] == true
      || r["profiling"] == true
      || r["reused_tokens"].as_u64().is_some_and(|n| n > 0)
      || !valid_answer(
        &output,
        r["result"]["stop_reason"].as_str().unwrap_or(""),
        r["cap"].as_u64().unwrap_or(0) as usize,
      )
      || !matches!(r["scope"].as_str(), Some("generation" | "turn"))
      || r["status"] != "measured"
      || r["width"]
        != if profile == Profile::Qwen35Pipeline {
          64
        } else {
          128
        }
      || r["single_rows"] != 0
      || r["history_trace"] == "on"
      || r["compile_backend"] != "specferry"
      || r["execution_backend"] != "specferry"
      || provenance::segments("specferry", &[&payload, r]) != "specferry"
      || r["result"]["ids"]
        .as_array()
        .is_none_or(|ids| r["output"] != ids.len())
      || !matches!(
        r["result"]["stop_reason"].as_str(),
        Some("eos" | "max_new_tokens")
      )
    {
      continue;
    }
    if let Some(obs) = Observation::from_row(r, json!({"file":file,"tag":r["tag"]})) {
      results.push(obs);
    }
  }
  if results.is_empty() {
    return Err("No matching complete untraced generations for the selected profile".into());
  }
  Ok(results)
}
