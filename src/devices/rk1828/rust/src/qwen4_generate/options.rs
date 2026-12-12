use super::diagnostics::Diagnostics;
use super::{numbers, validate_request, KvMode, Result, CAPACITY, USAGE};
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
    pub fn parse(arguments: &'a [OsString]) -> Result<Self> {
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
                Some("--prefill-m8") => config.prefill = Some(Path::new(value()?)),
                Some("--prefill-post-m8") => config.suffix = Some(Path::new(value()?)),
                Some("--prefill-pipeline") => config.pipeline = Some(number(value()?)?),
                Some("--core-groups") => config.core_groups = Some(number(value()?)?),
                Some("--workers-per-card") => config.workers_per_card = number(value()?)?,
                Some("--compare-pipeline") => config.compare = true,
                Some("--prefix-only") => config.prefix = true,
                Some("--snapshot") => config.diagnostics.snapshot = Some(value()?.into()),
                Some("--trace-request") => {
                    config.diagnostics.trace = Some((number(value()?)?, value()?.into()));
                }
                _ => return Err(USAGE.into()),
            }
        }
        config.validate()?;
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
        Ok(config)
    }

    pub fn core_groups(&self) -> usize {
        self.core_groups.unwrap_or(self.workers_per_card)
    }

    fn validate(&self) -> Result<()> {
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
    fn incompatible_schedule_flags_fail_before_loading_model_assets() {
        for flags in [
            "16 --prefill-pipeline 8",
            "16 --prefill-pipeline 0 --attention-kv ranged",
            "16 --prefill-pipeline 8 --attention-kv ranged --prefill-m8 bank",
            "16 --compare-pipeline",
            "16 --prefix-only --prefill-pipeline 8 --attention-kv ranged",
            "0 --prefill-pipeline 8 --attention-kv ranged",
            "16 --snapshot output",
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
