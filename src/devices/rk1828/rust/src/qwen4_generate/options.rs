use super::diagnostics::Diagnostics;
use super::{numbers, validate_request, KvMode, Result, CAPACITY, USAGE};
use specferry_rk1828::qwen4_delta::DeltaTeam;
use std::ffi::OsString;
use std::fs;
use std::path::Path;

pub(super) struct Options<'a> {
    pub manifest: &'a Path,
    pub turns: Vec<Vec<u32>>,
    pub count: usize,
    pub repeats: usize,
    pub conversation: Option<&'a str>,
    pub prefill: Option<&'a Path>,
    pub suffix: Option<&'a Path>,
    pub kv: KvMode,
    pub device_rows: bool,
    pub adjacent_rows: bool,
    pub paired_rows: bool,
    pub ranged_hidden: bool,
    pub delta_team: Option<DeltaTeam>,
    pub prepare_attention: bool,
    pub overlap_kv: bool,
    pub overlap_ple: bool,
    pub device_ple_history: bool,
    pub capture: Option<&'a Path>,
    pub replay: Option<&'a Path>,
    pub decode_inputs: Option<Vec<u32>>,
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
            repeats: 1,
            conversation: None,
            prefill: None,
            suffix: None,
            kv: KvMode::Full,
            device_rows: false,
            adjacent_rows: false,
            paired_rows: false,
            ranged_hidden: false,
            delta_team: None,
            prepare_attention: false,
            overlap_kv: false,
            overlap_ple: false,
            device_ple_history: false,
            capture: None,
            replay: None,
            decode_inputs: None,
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
                Some("--conversation") => match value()?.to_str() {
                    Some(mode @ ("replay" | "retain" | "compare")) => {
                        config.conversation = Some(mode)
                    }
                    _ => return Err(USAGE.into()),
                },
                Some("--attention-kv") => config.kv = KvMode::parse(value()?)?,
                Some("--device-rows") => config.device_rows = true,
                Some("--adjacent-rows") => config.adjacent_rows = true,
                Some("--paired-rows") => {
                    config.paired_rows = true;
                    config.adjacent_rows = true;
                }
                Some("--ranged-hidden") => config.ranged_hidden = true,
                Some("--delta-threads") => {
                    config.delta_team = DeltaTeam::for_decode(number(value()?)?)?
                }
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
        let (mut config, input) = Self::parse_flags(arguments)?;
        let input = fs::read_to_string(input)?;
        config.turns = if config.conversation.is_some() {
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
        for turn in &config.turns {
            validate_request(turn, config.count.max(1))?;
        }
        if (config.capture.is_some() || config.replay.is_some())
            && config.turns[0].len() != super::block::PROMPT
        {
            return Err("Block diagnostics require the 96-token prompt".into());
        }
        Ok(config)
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

    fn uses_w8_schedule(&self) -> bool {
        self.ranged_hidden
            || self.prepare_attention
            || self.overlap_kv
            || self.overlap_ple
            || self.device_ple_history
            || self.adjacent_rows
            || self.delta_team.is_some()
    }

    pub(super) fn validate_precision(&self, precision: &str) -> Result<()> {
        if precision == "W8A16" {
            return Ok(());
        }
        if self.uses_w8_schedule() {
            return Err("Optimized Decode scheduling requires the W8A16 package".into());
        }
        if self.prefill.is_some() {
            return Err("M8 prefill requires the W8A16 package".into());
        }
        if self.kv == KvMode::Full {
            return Ok(());
        }
        // Only this W4 placement was qualified against full-KV serial states.
        // Keep retained conversations and block captures on their checked paths.
        if precision == "W4A16"
            && self.four_worker_prompt()
            && self.capture.is_none()
            && self.replay.is_none()
        {
            return Ok(());
        }
        Err(
            "W4A16 ranged KV requires a single prompt, device rows and four workers per card"
                .into(),
        )
    }

    fn validate(&self) -> Result<()> {
        if (self.prepare_attention || self.overlap_kv) && (self.capture.is_some() || self.compare) {
            return Err(
                "Overlapped attention requires a single scheduling policy without block capture"
                    .into(),
            );
        }
        if self.paired_rows && self.workers_per_card != 5 {
            return Err("Paired rows require five workers per card".into());
        }
        if self.adjacent_rows && (self.capture.is_some() || self.replay.is_some()) {
            return Err("The four-layer block has no supported adjacent pair".into());
        }
        if self.uses_w8_schedule()
            && (!self.device_rows
                || self.pipeline != Some(1)
                || !matches!(self.workers_per_card, 4 | 5)
                || self.core_groups() != self.workers_per_card)
        {
            return Err("Optimized scheduling requires M1 device rows and four or five workers per card with matching core groups".into());
        }
        if (self.overlap_ple || self.device_ple_history)
            && (self.compare
                || self.capture.is_some()
                || self.replay.is_some()
                || self.diagnostics.trace.is_some())
        {
            return Err("PLE scheduling cannot be combined with tracing, block diagnostics or pipeline comparison".into());
        }
        if let Some(inputs) = &self.decode_inputs {
            if self.count < 2
                || inputs.len() != self.count - 1
                || inputs
                    .iter()
                    .any(|id| *id >= super::VOCAB || super::STOP_IDS.contains(id))
                || self.compare
                || self.conversation.is_some()
                || self.capture.is_some()
                || self.replay.is_some()
                || self.diagnostics.snapshot.is_some()
                || self.diagnostics.trace.is_some()
            {
                return Err("Decode replay requires N-1 valid non-stop token IDs and a single prompt without other diagnostics".into());
            }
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
            return Err(
                "Use positive repeats and request zero outputs only for --prefix-only".into(),
            );
        }
        if self.suffix.is_some() && self.prefill.is_none() {
            return Err("M8 prefill suffix requires the M8 projection and M1 gate bank".into());
        }
        if self.device_rows && (self.kv != KvMode::Ranged || self.prefill.is_some()) {
            return Err("Device rows require M1 graphs and ranged KV".into());
        }
        super::placement::core_map(self.workers_per_card, self.core_groups())?;
        if self.core_groups() > 1 && (self.pipeline != Some(1) || self.prefix) {
            return Err(
                "Core partitioning requires a full pipeline with one row per message".into(),
            );
        }
        if (self.prefix || self.compare) && (self.pipeline.is_none() || self.conversation.is_some())
        {
            return Err(
                "Prefix replay and pipeline comparisons need a single pipelined prompt".into(),
            );
        }
        if (self.compare || self.count > 2) && self.diagnostics.snapshot.is_some() {
            return Err("Use snapshots on a single arm with at most one Decode step".into());
        }
        if self
            .pipeline
            .is_some_and(|rows| !(1..=CAPACITY as usize).contains(&rows))
            || (self.pipeline.is_some() && self.kv != KvMode::Ranged)
            || (self.prefill.is_some()
                && (self.pipeline.is_some()
                    || self.diagnostics.snapshot.is_some()
                    || self.diagnostics.trace.is_some()))
        {
            return Err("Use 1–128 pipeline rows with ranged KV. M8 uses the original serial path without diagnostics".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Options, OsString};

    #[test]
    fn decode_threads_require_a_qualified_m1_pipeline_and_include_the_caller() {
        for (threads, valid) in [(1, true), (2, true), (3, false), (4, true)] {
            let args: Vec<_> = format!(
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --workers-per-card 4 --device-rows --delta-threads {threads} --replay-block fixture"
            ).split_whitespace().map(OsString::from).collect();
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
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
            }
        }
        let serial: Vec<_> = "manifest tokens 2 --delta-threads 2"
            .split_whitespace()
            .map(OsString::from)
            .collect();
        assert!(Options::parse_flags(&serial).is_err());
    }

    #[test]
    fn paired_rows_require_five_workers_and_w8_device_rows() {
        for (extra, valid) in [
            ("--workers-per-card 5 --device-rows", true),
            ("--workers-per-card 5", false),
            ("--workers-per-card 4 --device-rows", false),
            ("--workers-per-card 5 --device-rows --core-groups 4", false),
        ] {
            let args: Vec<_> = format!(
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --paired-rows {extra}"
            ).split_whitespace().map(OsString::from).collect();
            let parsed = Options::parse_flags(&args);
            assert_eq!(parsed.is_ok(), valid);
            if let Ok((options, _)) = parsed {
                assert!(options.paired_rows && options.adjacent_rows);
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
            }
        }
    }

    #[test]
    fn adjacent_rows_require_a_qualified_w8_device_pipeline() {
        for (extra, valid) in [
            ("--workers-per-card 4 --device-rows", true),
            ("--workers-per-card 5 --device-rows --ranged-hidden --overlap-kv --prepare-attention --overlap-ple", true),
            ("--workers-per-card 4 --device-rows --trace-request 1 trace", true),
            ("--workers-per-card 2 --device-rows", false),
            ("--workers-per-card 4", false),
            ("--workers-per-card 4 --device-rows --core-groups 5", false),
            ("--workers-per-card 4 --device-rows --replay-block fixture", false),
        ] {
            let args: Vec<_> = format!(
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --adjacent-rows {extra}"
            ).split_whitespace().map(OsString::from).collect();
            let parsed = Options::parse_flags(&args);
            assert_eq!(parsed.is_ok(), valid);
            if let Ok((options, _)) = parsed {
                assert!(options.adjacent_rows);
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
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
            (5, "--trace-request 1 trace", false),
        ] {
            let args: Vec<_> = format!(
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --workers-per-card {workers} --device-rows --overlap-ple {extra}"
            ).split_whitespace().map(OsString::from).collect();
            let parsed = Options::parse_flags(&args);
            assert_eq!(parsed.is_ok(), valid);
            if let Ok((options, _)) = parsed {
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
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
                    "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --device-rows --workers-per-card 4 {policy} {extra}"
                ).split_whitespace().map(OsString::from).collect();
                let parsed = Options::parse_flags(&args);
                assert_eq!(parsed.is_ok(), valid);
                if let Ok((options, _)) = parsed {
                    assert!(options.validate_precision("W4A16").is_err());
                    assert!(options.validate_precision("W8A16").is_ok());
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
            ("--workers-per-card 4 --trace-request 1 trace", false),
        ] {
            let args: Vec<_> = format!(
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --device-rows --device-ple-history {extra}"
            ).split_whitespace().map(OsString::from).collect();
            let parsed = Options::parse_flags(&args);
            assert_eq!(parsed.is_ok(), valid);
            if let Ok((options, _)) = parsed {
                assert!(options.device_ple_history);
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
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
                "manifest tokens 16 --attention-kv ranged --prefill-pipeline 1 --ranged-hidden {extra}"
            ).split_whitespace().map(OsString::from).collect();
            let parsed = Options::parse_flags(&args);
            assert_eq!(parsed.is_ok(), valid);
            if let Ok((options, _)) = parsed {
                assert!(options.validate_precision("W8A16").is_ok());
                assert!(options.validate_precision("W4A16").is_err());
            }
        }
    }

    #[test]
    fn ranged_w4_requires_the_qualified_placement() {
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
            assert_eq!(options.validate_precision("W4A16").is_ok(), valid);
            assert!(options.validate_precision("W8A16").is_ok());
        }
    }

    #[test]
    fn reject_short_or_invalid_forced_histories() {
        let args = ["manifest", "tokens", "3"].map(OsString::from);
        let (mut options, _) = Options::parse_flags(&args).unwrap();
        for ids in [
            vec![7],
            vec![7, super::super::VOCAB],
            vec![7, super::super::STOP_IDS[0]],
        ] {
            options.decode_inputs = Some(ids);
            assert!(options.validate().is_err());
        }
        options.decode_inputs = Some(vec![7, 8]);
        assert!(options.validate().is_ok());
    }

    #[test]
    fn incompatible_schedule_flags_fail_before_loading_model_assets() {
        for flags in [
            "16 --prefill-pipeline 8",
            "16 --prefill-pipeline 0 --attention-kv ranged",
            "16 --prefill-pipeline 8 --attention-kv ranged --prefill-m8 bank",
            "16 --compare-pipeline",
            "16 --prefix-only --prefill-pipeline 8 --attention-kv ranged",
            "0 --prefill-pipeline 8 --attention-kv ranged",
            "16 --snapshot output",
            "16 --capture-block output",
            "16 --attention-kv ranged --prefill-pipeline 1 --workers-per-card 4 --device-rows --capture-block a --replay-block b",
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
