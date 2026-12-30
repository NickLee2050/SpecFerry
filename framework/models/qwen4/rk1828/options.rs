use super::diagnostics::Diagnostics;
use super::package::{Package, STOP_IDS, VOCAB};
use super::{Result, USAGE};
use specferry_rk1828::qwen4_attention_graph::KvMode;
use specferry_rk1828::qwen4_delta::DeltaTeam;
use specferry_rk1828::runtime::generation::Mode;
use specferry_rk1828::runtime::package::numbers;
use specferry_rk1828::runtime::requests::{RequestOptions, RequestPlan};
use std::ffi::OsString;
use std::fs;
use std::path::Path;

pub(super) struct Options<'a> {
  pub manifest: &'a Path,
  pub turns: Vec<Vec<u32>>,
  pub count: usize,
  pub independent: bool,
  pub requests: RequestPlan,
  pub check_inputs: bool,
  pub repeats: usize,
  pub conversation: Option<&'a str>,
  pub verify_conversation: Option<&'a Path>,
  pub prefill: Option<&'a Path>,
  pub suffix: Option<&'a Path>,
  pub kv: KvMode,
  pub device_rows: bool,
  pub adjacent_rows: bool,
  pub paired_rows: bool,
  experimental_w4_pairs: bool,
  quantized_pairs: bool,
  pub compact_kv: Option<&'a Path>,
  pub delta_pairs: Option<&'a Path>,
  pub ranged_hidden: bool,
  pub delta_team: Option<DeltaTeam>,
  pub prepare_attention: bool,
  pub overlap_kv: bool,
  pub overlap_ple: bool,
  pub device_ple_history: bool,
  pub capture: Option<&'a Path>,
  pub replay: Option<&'a Path>,
  pub replay_window: Option<&'a Path>,
  pub joined_graphs: Option<&'a Path>,
  pub decode_inputs: Option<Vec<u32>>,
  pub verify_restore: bool,
  pub diagnostics: Diagnostics,
  pub pipeline: Option<usize>,
  pub workers_per_card: usize,
  core_groups: Option<usize>,
  pub compare: bool,
  pub prefix: bool,
}

fn number(value: &OsString) -> Result<usize> {
  Ok(value.to_str().ok_or("Expected an integer")?.parse()?)
}

impl<'a> Options<'a> {
  fn parse_flags(arguments: &'a [OsString]) -> Result<(Self, &'a OsString)> {
    let [manifest, input, count, rest @ ..] = arguments else {
      return Err(USAGE.into());
    };
    let mut config = Self {
      manifest: Path::new(manifest),
      turns: Vec::new(),
      count: number(count)?,
      independent: false,
      requests: RequestPlan::default(),
      check_inputs: false,
      repeats: 1,
      conversation: None,
      verify_conversation: None,
      prefill: None,
      suffix: None,
      kv: KvMode::Full,
      device_rows: false,
      adjacent_rows: false,
      paired_rows: false,
      experimental_w4_pairs: false,
      quantized_pairs: false,
      compact_kv: None,
      delta_pairs: None,
      ranged_hidden: false,
      delta_team: None,
      prepare_attention: false,
      overlap_kv: false,
      overlap_ple: false,
      device_ple_history: false,
      capture: None,
      replay: None,
      replay_window: None,
      joined_graphs: None,
      decode_inputs: None,
      verify_restore: false,
      diagnostics: Diagnostics::default(),
      pipeline: None,
      workers_per_card: 1,
      core_groups: None,
      compare: false,
      prefix: false,
    };
    let mut rest = rest;
    if let [value, tail @ ..] = rest {
      if !value.as_encoded_bytes().starts_with(b"--") {
        config.repeats = number(value)?;
        rest = tail;
      }
    }
    let mut seen = std::collections::HashSet::new();
    let mut args = rest.iter();
    while let Some(flag) = args.next() {
      if !seen.insert(flag) {
        return Err(format!("Duplicate option {flag:?}").into());
      }
      let mut value = || args.next().ok_or(USAGE);
      match flag.to_str() {
        Some("--independent-prompts") => config.independent = true,
        Some("--check-inputs") => config.check_inputs = true,
        Some("--verify-conversation") => config.verify_conversation = Some(Path::new(value()?)),
        Some("--conversation") => match value()?.to_str() {
          Some(mode @ ("replay" | "retain" | "compare")) => config.conversation = Some(mode),
          _ => return Err(USAGE.into()),
        },
        Some("--attention-kv") => config.kv = KvMode::parse(value()?)?,
        Some("--device-rows") => config.device_rows = true,
        Some("--adjacent-rows") => config.adjacent_rows = true,
        Some("--quantized-pairs") => config.quantized_pairs = true,
        Some("--experimental-w4-pairs") => config.experimental_w4_pairs = true,
        Some("--compact-kv-graphs") => config.compact_kv = Some(Path::new(value()?)),
        Some("--delta-pair-graphs") => config.delta_pairs = Some(Path::new(value()?)),
        Some("--paired-rows") => {
          config.paired_rows = true;
          config.adjacent_rows = true;
        }
        Some("--ranged-hidden") => config.ranged_hidden = true,
        Some("--delta-threads") => config.delta_team = DeltaTeam::for_decode(number(value()?)?)?,
        Some("--prepare-attention") => config.prepare_attention = true,
        Some("--overlap-kv") => config.overlap_kv = true,
        Some("--overlap-ple") => config.overlap_ple = true,
        Some("--device-ple-history") => config.device_ple_history = true,
        Some("--prefill-m8") => config.prefill = Some(Path::new(value()?)),
        Some("--prefill-post-m8") => config.suffix = Some(Path::new(value()?)),
        Some("--prefill-pipeline") => config.pipeline = Some(number(value()?)?),
        Some("--core-groups") => config.core_groups = Some(number(value()?)?),
        Some("--workers-per-card") => config.workers_per_card = number(value()?)?,
        Some("--compare-pipeline") => config.compare = true,
        Some("--prefix-only") => config.prefix = true,
        Some("--snapshot") => config.diagnostics.snapshot = Some(value()?.into()),
        Some("--capture-block") => config.capture = Some(Path::new(value()?)),
        Some("--replay-block") => config.replay = Some(Path::new(value()?)),
        Some("--replay-window") => config.replay_window = Some(Path::new(value()?)),
        Some("--joined-graphs") => config.joined_graphs = Some(Path::new(value()?)),
        Some("--verify-restore") => config.verify_restore = true,
        Some("--replay-decode") => {
          config.decode_inputs = Some(numbers(&fs::read_to_string(value()?)?)?);
        }
        Some("--trace-request") => {
          config.diagnostics.trace = Some((number(value()?)?, value()?.into()));
        }
        _ => return Err(USAGE.into()),
      }
    }
    config.validate()?;
    Ok((config, input))
  }

  pub fn parse(arguments: &'a [OsString]) -> Result<Self> {
    let (arguments, requests) = RequestOptions::split(arguments)?;
    let (mut config, input) = Self::parse_flags(arguments)?;
    let input = fs::read_to_string(input)?;
    config.turns = if config.conversation.is_some() || config.independent {
      input
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(numbers::<u32>)
        .collect::<Result<Vec<_>>>()?
    } else {
      vec![numbers(&input)?]
    };
    if config.conversation.is_some() && config.turns.len() < 2 {
      return Err("Conversation mode needs at least two input lines".into());
    }
    if config.turns.is_empty() {
      return Err("Expected at least one nonempty prompt".into());
    }
    if (config.capture.is_some() || config.replay.is_some())
      && config.turns[0].len() != super::block::PROMPT
    {
      return Err("Block diagnostics require the 96-token prompt".into());
    }
    config.requests = requests.plan(&config.turns, config.independent, config.count)?;
    Ok(config)
  }

  pub fn mode(&self) -> Mode<'static> {
    if self.prefix {
      Mode::Prefix
    } else {
      Mode::Generate(self.count)
    }
  }

  pub fn validate_package(&self, package: &Package<'_>) -> Result<()> {
    self.validate_variant(package.precision, package.policy.capacity())?;
    if self.verify_conversation.is_some() {
      let capacity = package.policy.capacity();
      let budget = self.turns.iter().try_fold(0usize, |used, prompt| {
        used.checked_add(prompt.len())?.checked_add(self.count)
      });
      if package.precision != "W8A16"
        || capacity != 128
        || self.turns.len() != 2
        || budget.is_none_or(|total| total > capacity)
      {
        return Err("Conversation verification requires two in-budget W8A16 C128 turns".into());
      }
    }
    if self.paired_rows
      && package.policy.capacity() == 2048
      && matches!(package.precision, "W6A16" | "W8A16")
      && (self.prefix
        || self.capture.is_some()
        || self.replay.is_some()
        || !self.device_rows
        || self.pipeline != Some(1)
        || !self.ranged_hidden
        || !self.overlap_kv
        || !self.overlap_ple
        || !self.prepare_attention
        || !self.device_ple_history
        || self.kv != KvMode::Ranged)
    {
      return Err("C2048 paired W6/W8 requires the full ranged device-row schedule".into());
    }
    if self.verify_restore && (package.precision != "W8A16" || package.policy.capacity() != 128) {
      return Err("State restoration is limited to W8A16 C128".into());
    }
    if self.quantized_pairs && package.policy.capacity() < 512 {
      return Err("Quantized pairs require C512 or larger".into());
    }
    if self.experimental_w4_pairs && package.policy.capacity() != 128 {
      return Err("The experimental W4 paired schedule requires C128".into());
    }
    if self.replay_window.is_some() && package.policy.capacity() != 512 {
      return Err("Paired window replay requires a C512 package".into());
    }
    if self
      .pipeline
      .is_some_and(|rows| rows > package.policy.capacity())
    {
      return Err("Pipeline rows exceed the compiled context capacity".into());
    }
    for (_, prompt, limit) in self.requests.scheduled(&self.turns, self.count) {
      let mode = if self.independent {
        Mode::Generate(limit)
      } else {
        self.mode()
      };
      package.policy.validate(prompt, mode)?;
      if let Some(inputs) = &self.decode_inputs {
        package.policy.validate(prompt, Mode::Forced(inputs))?;
      }
    }
    Ok(())
  }

  pub fn core_groups(&self) -> usize {
    self.core_groups.unwrap_or(self.workers_per_card)
  }

  fn four_worker_prompt(&self) -> bool {
    self.pipeline == Some(1)
      && self.workers_per_card == 4
      && self.core_groups() == 4
      && self.device_rows
      && self.conversation.is_none()
      && !self.compare
  }

  fn uses_optimized_schedule(&self) -> bool {
    self.ranged_hidden
      || self.prepare_attention
      || self.overlap_kv
      || self.overlap_ple
      || self.device_ple_history
      || self.adjacent_rows
      || self.delta_team.is_some()
  }

  // W8 predates replacement manifests. Never accept an unlabelled W8 bank
  // in the quantized schedule, even when its port dimensions match.
  fn check_replacement(&self, precision: &str, capacity: usize) -> Result<()> {
    for (root, kind) in [(self.compact_kv, "kv"), (self.delta_pairs, "join")] {
      if let Some(dir) = root {
        let marker = dir.join("replacement.tsv");
        if !matches!(capacity, 512 | 2048) {
          return Err("Paired graph replacements require C512 or C2048".into());
        }
        if capacity == 512 && precision == "W8A16" && !marker.try_exists()? {
          continue;
        }
        let expected = format!("qwen4-c{capacity}-v1\t{precision}\t{kind}\n");
        if fs::read_to_string(marker)? != expected {
          return Err("Replacement capacity, precision or graph kind mismatch".into());
        }
      }
    }
    Ok(())
  }

  fn validate_variant(&self, precision: &str, capacity: usize) -> Result<()> {
    self.check_replacement(precision, capacity)?;
    // Allow only the complete placement compared with serial W4 snapshots.
    // The reusable W8 flags alone must never select this experimental arm.
    if self.experimental_w4_pairs || self.quantized_pairs {
      let precision_matches = match (self.experimental_w4_pairs, self.quantized_pairs) {
        (true, false) => precision == "W4A16",
        (false, true) => matches!(precision, "W4A16" | "W6A16"),
        _ => false,
      };
      if precision_matches
        && self.kv == KvMode::Ranged
        && self.paired_rows
        && self.ranged_hidden
        && self.prepare_attention
        && self.overlap_kv
        && self.overlap_ple
        && self.device_ple_history
        && self
          .delta_team
          .as_ref()
          .is_some_and(|team| team.threads() == 4)
        && self.conversation.is_none()
        && (self.quantized_pairs || (self.compact_kv.is_none() && self.delta_pairs.is_none()))
      {
        return Ok(());
      }
      return Err(
        "Expected the complete quantized paired M1 schedule with four Decode \
          threads and independent requests"
          .into(),
      );
    }
    if precision == "W8A16" {
      return Ok(());
    }
    if self.uses_optimized_schedule() {
      return Err("Optimized Decode scheduling requires the W8A16 package".into());
    }
    if self.prefill.is_some() {
      return Err("M8 prefill requires the W8A16 package".into());
    }
    if self.kv == KvMode::Full {
      return Ok(());
    }
    // Keep the same four-worker placement for W4 and W6 state comparisons.
    // Keep retained conversations and block captures on their checked paths.
    if matches!(precision, "W4A16" | "W6A16")
      && self.four_worker_prompt()
      && self.capture.is_none()
      && self.replay.is_none()
    {
      return Ok(());
    }
    Err(
      "W4A16 and W6A16 ranged KV require a single prompt, device rows and four workers \
        per card"
        .into(),
    )
  }

  fn validate(&self) -> Result<()> {
    if self.verify_conversation.is_some()
      && (self.conversation != Some("compare")
        || self.repeats != 1
        || self.workers_per_card != 5
        || self.paired_rows
        || !self.adjacent_rows
        || !self.ranged_hidden
        || !self.prepare_attention
        || !self.overlap_kv
        || !self.overlap_ple
        || !self.device_ple_history
        || !self
          .delta_team
          .as_ref()
          .is_some_and(|team| team.threads() == 4)
        || self.diagnostics.trace.is_some()
        || self.diagnostics.snapshot.is_some())
    {
      return Err("Use --verify-conversation with one five-worker native M1 compare".into());
    }
    if self.verify_restore
      && (self.pipeline.is_some()
        || self.prefill.is_some()
        || self.decode_inputs.is_none()
        || self.repeats != 1
        || !(3..=5).contains(&self.count))
    {
      return Err("Use --verify-restore with one serial M1 replay of 2 to 4 Decode steps".into());
    }
    if self.independent
      && (self.conversation.is_some()
        || self.capture.is_some()
        || self.replay.is_some()
        || self.decode_inputs.is_some()
        || self.compare
        || self.prefix
        || self.diagnostics.trace.is_some()
        || self.diagnostics.snapshot.is_some())
    {
      return Err(
        "Independent prompts require generation without conversations or diagnostics".into(),
      );
    }
    if (self.prepare_attention || self.overlap_kv) && (self.capture.is_some() || self.compare) {
      return Err(
        "Overlapped attention requires a single scheduling policy without block capture".into(),
      );
    }
    if self.paired_rows && self.workers_per_card != 5 {
      return Err("Paired rows require five workers per card".into());
    }
    if (self.compact_kv.is_some() || self.delta_pairs.is_some())
      && (!self.paired_rows
        || self.kv != KvMode::Ranged
        || !self.ranged_hidden
        || self.pipeline != Some(1)
        || self.prefix
        || self.compare)
    {
      return Err(
        "Paired graph replacements require a complete single-row paired \
          pipeline with ranged KV and hidden transfers"
          .into(),
      );
    }
    if self.adjacent_rows && (self.capture.is_some() || self.replay.is_some()) {
      return Err("The four-layer block has no supported adjacent pair".into());
    }
    if self.uses_optimized_schedule()
      && (!self.device_rows
        || self.pipeline != Some(1)
        || !matches!(self.workers_per_card, 4 | 5)
        || self.core_groups() != self.workers_per_card)
    {
      return Err(
        "Optimized scheduling requires M1 device rows and four or five \
          workers per card with matching core groups"
          .into(),
      );
    }
    if (self.overlap_ple || self.device_ple_history)
      && (self.compare || self.capture.is_some() || self.replay.is_some())
    {
      return Err(
        "PLE scheduling cannot be combined with block diagnostics or pipeline comparison".into(),
      );
    }
    if let Some(inputs) = &self.decode_inputs {
      if self.count < 2
        || inputs.len() != self.count - 1
        || inputs
          .iter()
          .any(|id| *id >= VOCAB || STOP_IDS.contains(id))
        || self.compare
        || self.conversation.is_some()
        || self.capture.is_some()
        || self.replay.is_some()
        || self.diagnostics.snapshot.is_some()
        || self.diagnostics.trace.is_some()
      {
        return Err(
          "Decode replay requires N-1 valid non-stop token IDs and a single \
            prompt without other diagnostics"
            .into(),
        );
      }
    }
    if self.joined_graphs.is_some() && self.replay_window.is_none() {
      return Err("Joined graph replacements require --replay-window".into());
    }
    if self.replay_window.is_some()
      && (self.replay.is_none()
        || !self.ranged_hidden
        || !self.prepare_attention
        || !self.overlap_kv
        || self.check_inputs)
    {
      return Err(
        "Window replay requires --replay-block, --ranged-hidden, \
          --prepare-attention and --overlap-kv"
          .into(),
      );
    }
    if (self.capture.is_some() || self.replay.is_some())
      && (self.capture.is_some() == self.replay.is_some()
        || self.count != super::block::OUTPUTS
        || self.repeats != 1
        || !self.four_worker_prompt()
        || self.diagnostics.snapshot.is_some()
        || self.diagnostics.trace.is_some())
    {
      return Err(USAGE.into());
    }
    if self.repeats == 0 || self.prefix != (self.count == 0) {
      return Err("Use positive repeats and request zero outputs only for --prefix-only".into());
    }
    if self.suffix.is_some() && self.prefill.is_none() {
      return Err("M8 prefill suffix requires the M8 projection and M1 gate bank".into());
    }
    if self.device_rows && (self.kv != KvMode::Ranged || self.prefill.is_some()) {
      return Err("Device rows require M1 graphs and ranged KV".into());
    }
    super::placement::core_map(self.workers_per_card, self.core_groups())?;
    if self.core_groups() > 1 && (self.pipeline != Some(1) || self.prefix) {
      return Err("Core partitioning requires a full pipeline with one row per message".into());
    }
    if (self.prefix || self.compare) && (self.pipeline.is_none() || self.conversation.is_some()) {
      return Err("Prefix replay and pipeline comparisons need a single pipelined prompt".into());
    }
    if (self.compare || self.count > 2) && self.diagnostics.snapshot.is_some() {
      return Err("Use snapshots on a single arm with at most one Decode step".into());
    }
    if self.pipeline == Some(0)
      || (self.pipeline.is_some() && self.kv != KvMode::Ranged)
      || (self.prefill.is_some()
        && (self.pipeline.is_some()
          || self.diagnostics.snapshot.is_some()
          || self.diagnostics.trace.is_some()))
    {
      return Err(
        "Use positive pipeline rows with ranged KV. M8 uses the original \
          serial path without diagnostics"
          .into(),
      );
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::{Options, OsString};

  #[test]
  fn conversation_verification_keeps_the_native_c128_schedule_and_two_turn_budget() {
    use super::super::package::{tests::test_manifest, Package};
    let args = "manifest ids 8 --conversation compare --verify-conversation states \
      --attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 5 \
      --ranged-hidden --prepare-attention --overlap-kv --overlap-ple --device-ple-history \
      --adjacent-rows --delta-threads 4";
    let arguments = |text: &str| {
      text
        .split_whitespace()
        .map(OsString::from)
        .collect::<Vec<_>>()
    };
    let flags = arguments(args);
    let (mut opts, _) = Options::parse_flags(&flags).unwrap();
    let manifest = test_manifest();
    let package = Package::parse(&manifest).unwrap();
    opts.turns = vec![vec![1; 39], vec![2; 22]];
    opts.validate_package(&package).unwrap();
    let extended = manifest.replacen(
      "specferry-qwen4-c128-v1\tW8A16",
      "specferry-qwen4-v2\tW8A16\t512",
      1,
    );
    assert!(opts
      .validate_package(&Package::parse(&extended).unwrap())
      .is_err());
    opts.turns[1].resize(74, 2);
    assert!(opts.validate_package(&package).is_err());
    opts.turns.pop();
    assert!(opts.validate_package(&package).is_err());
    for other in [
      args.replace("compare", "retain"),
      args.replace("--adjacent-rows", "--paired-rows"),
      args.replace("--device-ple-history", ""),
      format!("{args} --trace-request 1 trace"),
      format!("{args} --snapshot diagnostic"),
    ] {
      assert!(Options::parse_flags(&arguments(&other)).is_err(), "{other}");
    }
    let original = arguments(&args.replace("--verify-conversation states", ""));
    assert!(Options::parse_flags(&original)
      .unwrap()
      .0
      .verify_conversation
      .is_none());
  }

  #[test]
  fn window_replacements_are_explicitly_limited_to_block_replay() {
    let base = "manifest ids 16 --attention-kv ranged --prefill-pipeline 1 \
      --workers-per-card 4 --device-rows --ranged-hidden --prepare-attention \
      --overlap-kv";
    for (extra, valid) in [
      ("--joined-graphs graphs", false),
      ("--replay-window rows", false),
      ("--replay-block fixture --joined-graphs graphs", false),
      ("--replay-block fixture --replay-window rows", true),
      (
        "--replay-block fixture --replay-window rows --joined-graphs graphs",
        true,
      ),
      (
        "--replay-block fixture --replay-window rows --paired-rows",
        false,
      ),
    ] {
      let args: Vec<_> = format!("{base} {extra}")
        .split_whitespace()
        .map(OsString::from)
        .collect();
      assert_eq!(Options::parse_flags(&args).is_ok(), valid, "{extra}");
    }
  }

  #[test]
  fn validate_each_prompt_against_the_manifest_before_loading() {
    use super::super::package::{tests::test_manifest, Package};

    let legacy = test_manifest();
    let extended = legacy.replacen(
      "specferry-qwen4-c128-v1\tW8A16",
      "specferry-qwen4-v2\tW8A16\t512",
      1,
    );
    let short = Package::parse(&legacy).unwrap();
    let long = Package::parse(&extended).unwrap();
    let args = [
      "manifest",
      "ids",
      "256",
      "--independent-prompts",
      "--check-inputs",
    ]
    .map(OsString::from);
    let (mut options, _) = Options::parse_flags(&args).unwrap();
    options.turns = vec![vec![1; 32], vec![2; 128]];
    assert!(options.validate_package(&short).is_ok());
    options.turns.push(vec![3; 512]);
    assert!(options.validate_package(&short).is_err());
    assert!(options.validate_package(&long).is_ok());
    options.turns.last_mut().unwrap().push(4);
    assert!(options.validate_package(&long).is_err());
  }

  #[test]
  fn forced_history_cannot_be_truncated_to_fit_context() {
    use super::super::package::{tests::test_manifest, Package};

    let manifest = test_manifest();
    let package = Package::parse(&manifest).unwrap();
    let args = ["manifest", "ids", "3"].map(OsString::from);
    let (mut options, _) = Options::parse_flags(&args).unwrap();
    options.decode_inputs = Some(vec![7, 8]);
    options.turns = vec![vec![2; 126]];
    assert!(options.validate_package(&package).is_ok());
    options.turns[0].push(3);
    assert!(options.validate_package(&package).is_err());
  }

  #[test]
  fn decode_threads_require_a_qualified_m1_pipeline_and_include_the_caller() {
    for (threads, valid) in [(1, true), (2, true), (3, false), (4, true)] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
          --workers-per-card 4 --device-rows --delta-threads {threads} --replay-block \
          fixture"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert_eq!(
          options
            .delta_team
            .as_ref()
            .map(|t| t.threads())
            .unwrap_or(1),
          threads
        );
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
    let serial: Vec<_> = "manifest tokens 2 --delta-threads 2"
      .split_whitespace()
      .map(OsString::from)
      .collect();
    assert!(Options::parse_flags(&serial).is_err());
  }

  #[test]
  fn w4_pairs_require_the_complete_opt_in_schedule() {
    let flags = "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
      --device-rows --workers-per-card 5 --ranged-hidden --prepare-attention \
      --overlap-kv --overlap-ple --device-ple-history --paired-rows --delta-threads 4 \
      --experimental-w4-pairs";
    for removed in [
      "",
      "--experimental-w4-pairs",
      "--paired-rows",
      "--overlap-kv",
      "--delta-threads 4",
    ] {
      let args: Vec<_> = flags
        .replace(removed, "")
        .split_whitespace()
        .map(OsString::from)
        .collect();
      let (options, _) = Options::parse_flags(&args).unwrap();
      assert_eq!(
        options.validate_variant("W4A16", 512).is_ok(),
        removed.is_empty()
      );
      assert_eq!(
        options.validate_variant("W8A16", 512).is_ok(),
        removed == "--experimental-w4-pairs"
      );
    }
  }

  #[test]
  fn quantized_pairs_require_complete_schedule_and_original_graphs() {
    let flags = "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
      --device-rows --workers-per-card 5 --ranged-hidden --prepare-attention \
      --overlap-kv --overlap-ple --device-ple-history --paired-rows --delta-threads 4 \
      --quantized-pairs";
    for extra in [
      "",
      " --experimental-w4-pairs",
      " --compact-kv-graphs w8",
      " --delta-pair-graphs w8",
    ] {
      let args: Vec<_> = format!("{flags}{extra}")
        .split_whitespace()
        .map(OsString::from)
        .collect();
      let (options, _) = Options::parse_flags(&args).unwrap();
      for precision in ["W4A16", "W6A16"] {
        assert_eq!(
          options.validate_variant(precision, 512).is_ok(),
          extra.is_empty()
        );
      }
      assert!(options.validate_variant("W8A16", 512).is_err());
    }
  }

  #[test]
  fn paired_rows_require_five_workers_and_w8_device_rows() {
    for (extra, valid) in [
      ("--workers-per-card 5 --device-rows", true),
      ("--workers-per-card 5", false),
      ("--workers-per-card 4 --device-rows", false),
      ("--workers-per-card 5 --device-rows --core-groups 4", false),
      (
        "--workers-per-card 5 --device-rows --compact-kv-graphs patch",
        false,
      ),
      (
        "--workers-per-card 5 --device-rows --ranged-hidden --compact-kv-graphs patch \
          --delta-pair-graphs patch",
        true,
      ),
    ] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --paired-rows \
          {extra}"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert!(options.paired_rows && options.adjacent_rows);
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
  }

  #[test]
  fn adjacent_rows_require_a_qualified_w8_device_pipeline() {
    for (extra, valid) in [
      ("--workers-per-card 4 --device-rows", true),
      (
        "--workers-per-card 5 --device-rows --ranged-hidden --overlap-kv \
          --prepare-attention --overlap-ple",
        true,
      ),
      (
        "--workers-per-card 4 --device-rows --trace-request 1 trace",
        true,
      ),
      ("--workers-per-card 2 --device-rows", false),
      ("--workers-per-card 4", false),
      ("--workers-per-card 4 --device-rows --core-groups 5", false),
      (
        "--workers-per-card 4 --device-rows --replay-block fixture",
        false,
      ),
    ] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
          --adjacent-rows {extra}"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert!(options.adjacent_rows);
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
  }

  #[test]
  fn early_projection_requires_disjoint_qualified_w8_stages() {
    for (workers, extra, valid) in [
      (4, "", true),
      (5, "", true),
      (4, "--core-groups 5", false),
      (2, "", false),
      (5, "--trace-request 1 trace", true),
    ] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
          --workers-per-card {workers} --device-rows --overlap-ple {extra}"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
  }

  #[test]
  fn attention_overlap_requires_ordered_w8_rows_and_compatible_diagnostics() {
    for policy in [
      "--prepare-attention",
      "--overlap-kv",
      "--prepare-attention --overlap-kv",
    ] {
      for (extra, valid) in [
        ("", true),
        ("--ranged-hidden --overlap-ple", true),
        ("--trace-request 1 trace", true),
        ("--capture-block capture", false),
        ("--core-groups 5", false),
        ("--compare-pipeline", false),
      ] {
        let args: Vec<_> = format!(
          "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
            --device-rows --workers-per-card 4 {policy} {extra}"
        )
        .split_whitespace()
        .map(OsString::from)
        .collect();
        let parsed = Options::parse_flags(&args);
        assert_eq!(parsed.is_ok(), valid);
        if let Ok((options, _)) = parsed {
          assert!(options.validate_variant("W4A16", 512).is_err());
          assert!(options.validate_variant("W8A16", 512).is_ok());
        }
      }
    }
  }

  #[test]
  fn device_ple_history_is_independent_of_projection_overlap() {
    for (extra, valid) in [
      ("--workers-per-card 4", true),
      ("--workers-per-card 5 --overlap-ple", true),
      ("--workers-per-card 2", false),
      ("--workers-per-card 5 --core-groups 4", false),
      ("--workers-per-card 4 --trace-request 1 trace", true),
    ] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --device-rows \
          --device-ple-history {extra}"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert!(options.device_ple_history);
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
  }

  #[test]
  fn ranged_hidden_requires_w8_device_rows_and_verified_placement() {
    for (extra, valid) in [
      ("--workers-per-card 4 --device-rows", true),
      ("--workers-per-card 5 --device-rows", true),
      ("--workers-per-card 4", false),
      ("--workers-per-card 4 --device-rows --core-groups 5", false),
      ("--workers-per-card 1 --device-rows", false),
    ] {
      let args: Vec<_> = format!(
        "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 \
          --ranged-hidden {extra}"
      )
      .split_whitespace()
      .map(OsString::from)
      .collect();
      let parsed = Options::parse_flags(&args);
      assert_eq!(parsed.is_ok(), valid);
      if let Ok((options, _)) = parsed {
        assert!(options.validate_variant("W8A16", 512).is_ok());
        assert!(options.validate_variant("W4A16", 512).is_err());
      }
    }
  }

  #[test]
  fn ranged_w4_and_w6_require_the_qualified_placement() {
    let flags = "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1";
    for (extra, valid) in [
      ("--workers-per-card 4 --device-rows", true),
      ("--workers-per-card 4", false),
      ("--workers-per-card 5 --device-rows", false),
      ("--workers-per-card 4 --device-rows --core-groups 5", false),
      (
        "--workers-per-card 4 --device-rows --capture-block fixture",
        false,
      ),
    ] {
      let args: Vec<_> = format!("{flags} {extra}")
        .split_whitespace()
        .map(OsString::from)
        .collect();
      let (options, _) = Options::parse_flags(&args).unwrap();
      assert_eq!(options.validate_variant("W4A16", 512).is_ok(), valid);
      assert_eq!(options.validate_variant("W6A16", 512).is_ok(), valid);
      assert!(options.validate_variant("W8A16", 512).is_ok());
    }
  }

  #[test]
  fn reject_short_or_invalid_forced_histories() {
    let args = ["manifest", "tokens", "3"].map(OsString::from);
    let (mut options, _) = Options::parse_flags(&args).unwrap();
    for ids in [vec![7], vec![7, super::VOCAB], vec![7, super::STOP_IDS[0]]] {
      options.decode_inputs = Some(ids);
      assert!(options.validate().is_err());
    }
    options.decode_inputs = Some(vec![7, 8]);
    assert!(options.validate().is_ok());
    options.verify_restore = true;
    assert!(options.validate().is_ok());
    options.repeats = 2;
    assert!(options.validate().is_err());
    options.repeats = 1;
    options.decode_inputs = None;
    assert!(options.validate().is_err());
  }

  #[test]
  fn incompatible_schedule_flags_fail_before_loading_model_assets() {
    for flags in [
      "16 --independent-prompts --conversation retain",
      "16 --independent-prompts --trace-request 1 path",
      "16 --independent-prompts --attention-kv ranged --prefill-pipeline 1 \
        --compare-pipeline",
      "16 --prefill-pipeline 8",
      "16 --prefill-pipeline 0 --attention-kv ranged",
      "16 --prefill-pipeline 8 --attention-kv ranged --prefill-m8 bank",
      "16 --compare-pipeline",
      "16 --prefix-only --prefill-pipeline 8 --attention-kv ranged",
      "0 --prefill-pipeline 8 --attention-kv ranged",
      "16 --snapshot output",
      "16 --capture-block output",
      "16 --attention-kv ranged --prefill-pipeline 1 --workers-per-card 4 \
        --device-rows --capture-block a --replay-block b",
      "16 --attention-kv ranged --attention-kv full",
      "16 --device-rows",
      "16 --device-rows --attention-kv ranged --prefill-m8 bank",
      "16 --workers-per-card 2",
      "16 --core-groups 2",
      "16 --prefill-pipeline 1 --attention-kv ranged --workers-per-card 3",
      "16 --prefill-pipeline 1 --attention-kv ranged --workers-per-card 4 --core-groups 2",
      "16 --prefill-pipeline 1 --attention-kv ranged --core-groups 3",
      "16 --prefill-pipeline 1 --attention-kv ranged --workers-per-card 0",
      "16 --prefill-pipeline 8 --attention-kv ranged --workers-per-card 2",
      "0 --prefill-pipeline 1 --attention-kv ranged --workers-per-card 2 --prefix-only",
    ] {
      let args: Vec<_> = format!("manifest tokens {flags}")
        .split_whitespace()
        .map(OsString::from)
        .collect();
      let error = Options::parse(&args).err().unwrap();
      assert!(
        error.downcast_ref::<std::io::Error>().is_none(),
        "{flags}: {error}"
      );
    }
  }
}
