//! Pool independent generation records from the Rust and C++ board runners.
//! Keep this executable std-only so an analysis host does not need the device SDK.
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::ExitCode;
use std::str::FromStr;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str =
    "Usage: specferry_rk1828_length_report [--pool-by-length] [--allow-id-mismatch] [--arm NAME] LOG...
Use one model and one ordered set of independent prompts per invocation.
Default to one log and one request per length. Use --pool-by-length only for reviewed groups. Output is tab-separated.
Select one schedule when logs include several. Gemma examples: single:0, wide:0, tail:2.
Qwen examples: Full, PipelineDelta, serial:ranged:4 (KV mode and DeltaNet threads).
Excludes repeat-zero controls. For dense runners reset includes validation.
For each input length and request number, compare all generated IDs against the first sample.
Differences print to stderr and fail after the table unless --allow-id-mismatch is set.";

const HEADER: &str = "input_tokens\tsamples\toutput_tokens\teos\teos_ratio\tlimit_stops\tcapacity_stops\t\
                      ttft_median_s\twall_s\toutput_tok_s\tdecode_tokens\tdecode_s\tpost_first_tok_s\t\
                      reset_median_s\treset_total_s\tid_mismatches";

enum Stop {
    Eos,
    Limit,
    Capacity,
}

struct Sample<'a> {
    path: &'a Path,
    line: usize,
    request: usize,
    repeat: usize,
    ids: Vec<u32>,
    stop: Stop,
    ttft: f64,
    wall: f64,
    reset: f64,
}

#[derive(Default)]
struct Groups<'a> {
    pool_by_length: bool,
    deployment: BTreeMap<&'static str, String>,
    filter: Option<&'a str>,
    arm: Option<String>,
    samples: BTreeMap<usize, Vec<Sample<'a>>>,
}

fn field<'a>(line: &'a str, key: &str) -> Result<&'a str> {
    line.split_ascii_whitespace()
        .filter_map(|item| item.split_once('='))
        .find_map(|(name, value)| (name == key).then_some(value))
        .ok_or_else(|| format!("Missing {key}").into())
}

fn number<T: FromStr>(line: &str, key: &str) -> Result<T> {
    field(line, key)?
        .parse()
        .map_err(|_| format!("Invalid {key}").into())
}

fn after_rate(next: &mut impl FnMut() -> Result<String>) -> Result<String> {
    let line = next()?;
    if line.trim_start().starts_with("post_first_tok_s=") {
        next()
    } else {
        Ok(line)
    }
}

fn trial_number(header: &str) -> Result<usize> {
    // The multi-prompt runners number trials from zero, request logs from one.
    number::<usize>(header, "trial")?
        .checked_add(1)
        .ok_or_else(|| "Invalid trial".into())
}

/// Field order differs across the independent, Gemma and dense runners.
struct Record {
    arm: String,
    request: usize,
    input: usize,
    timings: String,
    reset: f64,
    ids: String,
    stop: String,
}

fn read_record(
    header: &str,
    prompt: Option<(usize, usize)>,
    independent_arm: &str,
    mut next: impl FnMut() -> Result<String>,
) -> Result<Record> {
    if header.starts_with("request=") {
        return Ok(Record {
            arm: independent_arm.to_owned(),
            request: number(header, "request")?,
            input: number(header, "input_tokens")?,
            timings: next()?,
            reset: number(&after_rate(&mut next)?, "reset_s")?,
            ids: next()?,
            stop: field(&next()?, "stop_reason")?.to_owned(),
        });
    }
    if header.starts_with("trial=") {
        let timings = next()?;
        let wide = number::<bool>(&timings, "wide")?;
        let tail = number::<usize>(header, "m1_tail")?;
        let schedule = match (wide, tail) {
            (false, 0) => "single",
            (true, 0) => "wide",
            (true, _) => "tail",
            _ => return Err("Single-row Gemma cannot switch to a tail".into()),
        };
        // E4B prints an explicit schedule, 12B encodes it in m1_tail.
        if field(header, "schedule").is_ok_and(|name| name != schedule) {
            return Err("Gemma schedule does not match the selected bank".into());
        }
        return Ok(Record {
            arm: format!("{schedule}:{tail}"),
            request: trial_number(header)?,
            input: number(&timings, "input_tokens")?,
            reset: number(&timings, "reset_s")?,
            ids: next()?,
            stop: field(&timings, "stop_reason")?.to_owned(),
            timings,
        });
    }
    let (request, input) = prompt.ok_or("Missing input length for dense schedule")?;
    let reset = number(&next()?, "reset_and_validate_s")?;
    let kv = next()?;
    let sync = field(&kv, "kv_sync")?;
    let arm = if header.starts_with("delta_threads=") {
        let threads = number::<usize>(header, "delta_threads")?;
        if threads == 0 || !matches!(sync, "full" | "ranged") {
            return Err("Invalid serial thread count or KV mode".into());
        }
        format!("serial:{sync}:{threads}")
    } else {
        let schedule = field(header, "schedule")?;
        let expected = if schedule == "Full" { "full" } else { "ranged" };
        if sync != expected {
            return Err("Dense schedule does not match KV mode".into());
        }
        schedule.to_owned()
    };
    Ok(Record {
        arm,
        request,
        input,
        reset,
        timings: next()?,
        stop: field(&after_rate(&mut next)?, "stop_reason")?.to_owned(),
        ids: next()?,
    })
}

fn validate<'a>(
    path: &'a Path,
    line: usize,
    record: Record,
) -> Result<(String, usize, Sample<'a>)> {
    let Record {
        arm,
        request,
        input,
        timings,
        reset,
        ids,
        stop,
    } = record;
    let repeat = number(&timings, "repeat")?;
    let output: usize = number(&timings, "output_tokens")?;
    let ttft: f64 = number(&timings, "ttft_s")?;
    let wall: f64 = number(&timings, "wall_s")?;

    if input == 0 || output == 0 || request == 0 || (repeat == 0 && !arm.starts_with("serial:")) {
        return Err("Expected positive request, repeat and token counts".into());
    }
    if !ttft.is_finite()
        || !wall.is_finite()
        || !reset.is_finite()
        || ttft <= 0.0
        || wall < ttft
        || (output > 1 && wall == ttft)
        || reset < 0.0
    {
        return Err("Invalid generation or reset durations".into());
    }
    let mut words = ids.split_ascii_whitespace();
    if words.next() != Some("ids") {
        return Err("Missing generated IDs".into());
    }
    let ids = words
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if ids.len() != output {
        return Err(format!("Expected {output} generated IDs, found {}", ids.len()).into());
    }
    let stop = match stop.as_str() {
        "eos" => Stop::Eos,
        "max_new_tokens" => Stop::Limit,
        "capacity" => Stop::Capacity,
        other => return Err(format!("Invalid generation stop reason {other:?}").into()),
    };
    Ok((
        arm,
        input,
        Sample {
            path,
            line,
            request,
            repeat,
            ids,
            stop,
            ttft,
            wall,
            reset,
        },
    ))
}

fn read_log<'a>(path: &'a Path, input: impl BufRead, groups: &mut Groups<'a>) -> Result<()> {
    let mut lines = input.lines().enumerate();
    let mut found = false;
    let mut dense_prompt = None;
    let mut pending_prompt = false;
    let mut independent_arm = String::from("independent");
    while let Some((index, text)) = lines.next() {
        let text = text?;
        let header = text.trim_start();
        let line = index + 1;
        let context = |error| format!("{}:{line}: {error}", path.display());
        if header.starts_with("arm=") {
            independent_arm = field(header, "arm").map_err(context)?.to_owned();
            continue;
        }
        // Single-prompt dense logs store input length at setup. In multi-prompt
        // logs a trial header supplies the length for all following schedules.
        if header.starts_with("precision=") {
            // Old logs omit some metadata. Reject explicit conflicts even for opt-in pooling.
            for key in ["precision", "capacity", "rows", "packed", "wide_ports"] {
                if let Ok(value) = field(header, key) {
                    let first = groups
                        .deployment
                        .entry(key)
                        .or_insert_with(|| value.to_owned());
                    if first.as_str() != value {
                        return Err(format!(
                            "{}:{line}: incompatible {key} values {first} and {value}",
                            path.display()
                        )
                        .into());
                    }
                }
            }
            dense_prompt = number(header, "input_tokens").ok().map(|n| (1, n));
            continue;
        }
        if header.starts_with("trial=") && field(header, "n").is_ok() {
            if pending_prompt {
                return Err(
                    format!("{}:{line}: dense trial without timings", path.display()).into(),
                );
            }
            dense_prompt = Some((
                trial_number(header).map_err(context)?,
                number(header, "n").map_err(context)?,
            ));
            pending_prompt = true;
            continue;
        }
        // Audit warm-ups lack a trial header and use repeat zero.
        if header.starts_with("wide=") && number::<usize>(header, "repeat").map_err(context)? != 0 {
            return Err(
                format!("{}:{line}: Gemma generation without trial", path.display()).into(),
            );
        }
        if header.starts_with("repeat=") && header.contains(" output_tokens=") {
            return Err(format!(
                "{}:{}: generation without request header, use --independent-prompts",
                path.display(),
                index + 1
            )
            .into());
        }
        if !["request=", "trial=", "schedule=", "delta_threads="]
            .iter()
            .any(|prefix| header.starts_with(prefix))
        {
            continue;
        }
        let (arm, length, sample) = read_record(header, dense_prompt, &independent_arm, || {
            let (_, text) = lines.next().ok_or("Incomplete request at end of file")?;
            Ok(text?)
        })
        .and_then(|record| validate(path, line, record))
        .map_err(context)?;
        if sample.repeat != 0 {
            pending_prompt = false;
        }
        if sample.repeat == 0 || groups.filter.is_some_and(|name| name != arm) {
            continue;
        }
        if let Some(prior) = &groups.arm {
            if *prior != arm {
                return Err(format!(
                    "{}:{line}: mixed schedules {prior} and {arm}, select --arm NAME",
                    path.display()
                )
                .into());
            }
        } else {
            groups.arm = Some(arm);
        }
        let previous = groups.samples.entry(length).or_default();
        if !groups.pool_by_length
            && previous
                .iter()
                .any(|prior| prior.request != sample.request || prior.repeat == sample.repeat)
        {
            return Err(format!(
                "{}:{line}: ambiguous input length {length}, split the log or explicitly pool compatible requests",
                path.display()
            ).into());
        }
        previous.push(sample);
        found = true;
    }
    if pending_prompt {
        return Err(format!("{}: unfinished dense trial", path.display()).into());
    }
    if !found {
        return Err(format!("{}: no matching independent requests", path.display()).into());
    }
    Ok(())
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn report_difference(
    diagnostics: &mut impl Write,
    length: usize,
    expected: &Sample<'_>,
    actual: &Sample<'_>,
) -> io::Result<()> {
    let offset = expected
        .ids
        .iter()
        .zip(&actual.ids)
        .take_while(|(a, b)| a == b)
        .count();
    let token = |sample: &Sample<'_>| {
        sample
            .ids
            .get(offset)
            .map_or_else(|| "end".to_owned(), u32::to_string)
    };
    writeln!(
        diagnostics,
        "{}:{} request={} repeat={} input_tokens={length} token={} got {}, expected {} from {}:{} repeat={}",
        actual.path.display(),
        actual.line,
        actual.request,
        actual.repeat,
        offset + 1,
        token(actual),
        token(expected),
        expected.path.display(),
        expected.line,
        expected.repeat,
    )
}

fn report(
    groups: &Groups<'_>,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
    allow_id_mismatch: bool,
) -> Result<()> {
    writeln!(output, "{HEADER}")?;
    let mut total_mismatches = 0;
    for (&length, samples) in &groups.samples {
        let count = samples.len();
        let mut references = BTreeMap::new();
        let (mut eos, mut limit, mut capacity, mut mismatches) = (0, 0, 0, 0);
        let mut tokens = 0;
        let (mut wall, mut decode, mut reset) = (0.0, 0.0, 0.0);
        for sample in samples {
            let reference = references.entry(sample.request).or_insert(sample);
            if reference.ids != sample.ids {
                mismatches += 1;
                report_difference(diagnostics, length, reference, sample)?;
            }
            match sample.stop {
                Stop::Eos => eos += 1,
                Stop::Limit => limit += 1,
                Stop::Capacity => capacity += 1,
            }
            tokens += sample.ids.len();
            wall += sample.wall;
            decode += sample.wall - sample.ttft;
            reset += sample.reset;
        }
        total_mismatches += mismatches;
        let ratio = eos as f64 / count as f64;
        let ttft = median(samples.iter().map(|sample| sample.ttft).collect());
        let reset_median = median(samples.iter().map(|sample| sample.reset).collect());
        let output_rate = tokens as f64 / wall;
        let decode_tokens = tokens - count;
        let decode_rate = if decode_tokens > 0 {
            format!("{:.6}", decode_tokens as f64 / decode)
        } else {
            "NA".to_owned()
        };
        writeln!(
            output,
            "{length}\t{count}\t{tokens}\t{eos}\t{ratio:.6}\t{limit}\t{capacity}\t\
             {ttft:.6}\t{wall:.6}\t{output_rate:.6}\t{decode_tokens}\t{decode:.6}\t{decode_rate}\t\
             {reset_median:.6}\t{reset:.6}\t{mismatches}"
        )?;
    }
    output.flush()?;
    if total_mismatches > 0 && !allow_id_mismatch {
        return Err(format!("Inconsistent generated IDs in {total_mismatches} sample(s)").into());
    }
    Ok(())
}

fn run(arguments: &[OsString]) -> Result<()> {
    let mut allow_id_mismatch = false;
    let mut groups = Groups::default();
    let mut paths = arguments;
    loop {
        match paths {
            [flag, rest @ ..] if flag == "--pool-by-length" && !groups.pool_by_length => {
                groups.pool_by_length = true;
                paths = rest;
            }
            [flag, rest @ ..] if flag == "--allow-id-mismatch" && !allow_id_mismatch => {
                allow_id_mismatch = true;
                paths = rest;
            }
            [flag, name, rest @ ..] if flag == "--arm" && groups.filter.is_none() => {
                groups.filter = Some(name.to_str().ok_or(USAGE)?);
                paths = rest;
            }
            _ => break,
        }
    }
    if paths.is_empty()
        || paths
            .iter()
            .any(|arg| arg.as_encoded_bytes().starts_with(b"--"))
    {
        return Err(USAGE.into());
    }
    if paths.len() > 1 && !groups.pool_by_length {
        return Err("Multiple logs require reviewed inputs and --pool-by-length".into());
    }
    for path in paths.iter().map(Path::new) {
        let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
        read_log(path, BufReader::new(file), &mut groups)?;
    }
    report(
        &groups,
        &mut io::stdout().lock(),
        &mut io::stderr().lock(),
        allow_id_mismatch,
    )
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if let Err(error) = run(&args) {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: &str = "\
precision=W8A16 input_tokens=900 prepare_s=99.000000
request=1 input_tokens=96
repeat=1 output_tokens=3 ttft_s=1 wall_s=3 output_tok_s=1
post_first_tok_s=1
reset_s=0.25
ids 7 4 5
stop_reason=eos
requests=1 eos=1 capacity_stops=0 limit_stops=0
";
    const SECOND: &str = "\
request=2 input_tokens=96
repeat=1 output_tokens=2 ttft_s=3 wall_s=7 output_tok_s=0.285714
post_first_tok_s=0.25
reset_s=0.75
ids 11 12
stop_reason=capacity
request=3 input_tokens=32
repeat=1 output_tokens=1 ttft_s=2 wall_s=2 output_tok_s=0.5
reset_s=0
ids 22
stop_reason=max_new_tokens
";

    #[test]
    fn pooling_rejects_conflicting_deployments() {
        let mut groups = Groups {
            pool_by_length: true,
            ..Groups::default()
        };
        read_log(Path::new("one"), FIRST.as_bytes(), &mut groups).unwrap();
        let other = FIRST.replace("W8A16", "W6A16");
        assert!(read_log(Path::new("two"), other.as_bytes(), &mut groups).is_err());
    }

    #[test]
    fn rejects_ambiguous_lengths_by_default() {
        let mut groups = Groups::default();
        read_log(Path::new("one"), FIRST.as_bytes(), &mut groups).unwrap();
        assert!(read_log(Path::new("two"), SECOND.as_bytes(), &mut groups).is_err());
    }

    #[test]
    fn pools_counts_and_durations_instead_of_averaging_rates() {
        let mut groups = Groups {
            pool_by_length: true,
            ..Groups::default()
        };
        read_log(Path::new("one"), FIRST.as_bytes(), &mut groups).unwrap();
        read_log(Path::new("two"), SECOND.as_bytes(), &mut groups).unwrap();
        let mut output = Vec::new();
        report(&groups, &mut output, &mut Vec::new(), false).unwrap();
        let output = String::from_utf8(output).unwrap();
        let mut rows = output.lines();
        assert_eq!(rows.next(), Some(HEADER));
        assert_eq!(
            rows.next().unwrap(),
            "32\t1\t1\t0\t0.000000\t1\t0\t2.000000\t2.000000\t0.500000\t0\t0.000000\tNA\t0.000000\t0.000000\t0"
        );
        assert_eq!(
            rows.next().unwrap(),
            "96\t2\t5\t1\t0.500000\t0\t1\t2.000000\t10.000000\t0.500000\t3\t6.000000\t0.500000\t0.500000\t1.000000\t0"
        );
        assert_eq!(rows.next(), None);
    }

    #[test]
    fn reports_conflicting_repeats_across_logs_and_fails_after_writing_the_table() {
        let mut groups = Groups {
            pool_by_length: true,
            ..Groups::default()
        };
        read_log(Path::new("one"), FIRST.as_bytes(), &mut groups).unwrap();
        let repeat = FIRST.replace("repeat=1", "repeat=2");
        read_log(Path::new("two"), repeat.as_bytes(), &mut groups).unwrap();
        let changed = repeat.replace("7 4 5", "7 6 5");
        read_log(Path::new("three"), changed.as_bytes(), &mut groups).unwrap();
        for allow in [false, true] {
            let mut output = Vec::new();
            let mut diagnostics = Vec::new();
            assert_eq!(
                report(&groups, &mut output, &mut diagnostics, allow).is_ok(),
                allow
            );
            assert!(output.ends_with(b"\t1\n"));
            let diagnostics = String::from_utf8(diagnostics).unwrap();
            assert!(diagnostics.contains("three:2 request=1 repeat=2"));
            assert!(diagnostics.contains("token=2 got 6, expected 4 from one:2"));
        }
    }

    #[test]
    fn gemma_audits_are_excluded_and_tail_thresholds_are_distinct() {
        let timings = "wide=true repeat=1 input_tokens=385 output_tokens=2 reset_s=0.3 ttft_s=4 wall_s=5 stop_reason=eos\nids 7 8\n";
        let log = format!(
            "audit=wide m1_tail=0\nwide=true repeat=0 input_tokens=23\nids 42\n\
             forced=true predicted=[7, 8]\ntrial=0 schedule=wide m1_tail=0\n{timings}\
             trial=0 schedule=tail m1_tail=2\n{timings}"
        );
        let path = Path::new("e4b");
        assert!(read_log(path, log.as_bytes(), &mut Groups::default()).is_err());
        let mut groups = Groups {
            filter: Some("tail:2"),
            ..Groups::default()
        };
        read_log(path, log.as_bytes(), &mut groups).unwrap();
        assert_eq!(groups.samples.len(), 1);
        let samples = &groups.samples[&385];
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].request, 1);
        assert_eq!(samples[0].reset, 0.3);

        let mut groups = Groups::default();
        let log =
            format!("audit_wide=true m1_tail=2 predictions=[7]\ntrial=0 m1_tail=0\n{timings}");
        read_log(Path::new("12b"), log.as_bytes(), &mut groups).unwrap();
        assert_eq!(groups.arm.as_deref(), Some("wide:0"));
        for tail in [1, 2] {
            let variant = format!("trial=0 m1_tail={tail}\n{timings}");
            assert!(read_log(path, variant.as_bytes(), &mut groups).is_err());
        }
    }

    #[test]
    fn dense_trials_override_setup_and_keep_repeats_under_each_schedule() {
        let sample = "reset_and_validate_s=0.1\nkv_sync=ranged\nrepeat=1 output_tokens=2 ttft_s=1 wall_s=2\npost_first_tok_s=1\nstop_reason=eos\nids 3 4\n";
        let trial =
            format!("trial=0 n=384\nschedule=PipelineDelta\n{sample}schedule=Ranged\n{sample}");
        let setup = "precision=W4A16 capacity=512 input_tokens=51 prepare_s=31\n";
        let log = format!(
            "{setup}{trial}schedule=PipelineDelta\n{}",
            sample.replace("repeat=1", "repeat=2")
        );
        let path = Path::new("9b");
        assert!(read_log(path, log.as_bytes(), &mut Groups::default()).is_err());
        let mut groups = Groups {
            filter: Some("PipelineDelta"),
            ..Groups::default()
        };
        read_log(path, log.as_bytes(), &mut groups).unwrap();
        assert_eq!(groups.samples.len(), 1);
        assert_eq!(groups.samples[&384].len(), 2);
        let serial = format!(
            "{setup}delta_threads=1\n{}delta_threads=4\n{sample}",
            sample.replace("repeat=1", "repeat=0")
        );
        let mut groups = Groups::default();
        read_log(path, serial.as_bytes(), &mut groups).unwrap();
        assert_eq!(groups.arm.as_deref(), Some("serial:ranged:4"));
        assert_eq!(groups.samples[&51].len(), 1);
    }

    #[test]
    fn rejects_truncated_replay_or_malformed_records() {
        for text in [
            "forced_repeat=1 steps=15".to_owned(),
            FIRST.replace("wall_s=3", "wall_s=0"),
            FIRST.replace("ttft_s=1", "ttft_s=NaN"),
            FIRST.replace("reset_s=0.25", "reset_s=-1"),
            FIRST.replace("7 4 5", "7 4"),
            FIRST.replace("stop_reason=eos", "stop_reason=forced"),
            format!("{FIRST}request=2 input_tokens=96"),
            format!("{FIRST}repeat=2 output_tokens=1"),
            format!("{FIRST}trial=0 n=128"),
            format!("{FIRST}trial=0 m1_tail=0"),
        ] {
            let error =
                read_log(Path::new("bad"), text.as_bytes(), &mut Groups::default()).unwrap_err();
            assert!(error.to_string().starts_with("bad:"));
        }
    }
}
