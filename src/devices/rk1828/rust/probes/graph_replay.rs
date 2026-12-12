use specferry_rk1828::graph::{Graph, Port};
use std::collections::BTreeSet;
use std::env;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const CARD_COUNT: usize = 4;
const USAGE: &str = "Usage: specferry_rk1828_pipeline STAGES.tsv INPUT_ROWS.bin OUTPUT_ROWS.bin";

struct StageSpec<'a> {
    device: &'a str,
    directory: PathBuf,
    first_core: u32,
    input: &'a str,
    output: &'a str,
    feedback: Vec<(&'a str, &'a str)>,
    feeds: Vec<(&'a str, PathBuf)>,
}

struct Feed<'graph, 'name> {
    name: &'name str,
    port: Port<'graph>,
    rows: Vec<u8>,
}

struct StagePorts<'graph, 'name> {
    input: Port<'graph>,
    output: Port<'graph>,
    feedback: Vec<(Port<'graph>, Port<'graph>)>,
    feeds: Vec<Feed<'graph, 'name>>,
}

struct StageTiming {
    execution: Duration,
    transfer: Duration,
    state_commit: Duration,
    host_input: Duration,
}

struct Execution {
    results: Vec<u8>,
    timings: Vec<StageTiming>,
    rows: usize,
}

fn parse_stages<'a>(contents: &'a str, base: &Path) -> Result<Vec<StageSpec<'a>>, String> {
    let mut stages: Vec<StageSpec<'a>> = Vec::new();
    let mut cards = Vec::new();
    for (index, line) in contents.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        if fields.first() == Some(&"input") {
            let ["input", port, path] = fields.as_slice() else {
                return Err(format!(
                    "Line {} requires an input name and row file",
                    index + 1
                ));
            };
            let stage = stages
                .last_mut()
                .ok_or("An external input must follow its stage")?;
            if port.is_empty()
                || path.is_empty()
                || *port == stage.input
                || stage.feedback.iter().any(|&(name, _)| name == *port)
                || stage.feeds.iter().any(|(name, _)| name == port)
                || stage.feedback.len() + stage.feeds.len() + 1 >= 128
            {
                return Err(format!(
                    "Line {} has an invalid or repeated input",
                    index + 1
                ));
            }
            stage.feeds.push((port, base.join(path)));
            continue;
        }
        let [device, directory, core, input, output, state_fields @ ..] = fields.as_slice() else {
            return Err(format!(
                "Line {} must start with five tab-separated stage fields",
                index + 1
            ));
        };
        let first_core = core
            .parse()
            .ok()
            .filter(|&value| value < 8)
            .ok_or_else(|| format!("Line {} has an invalid first core", index + 1))?;
        if fields.iter().any(|field| field.is_empty()) {
            return Err(format!("Line {} has an empty field", index + 1));
        }
        if state_fields.len() % 2 != 0 || state_fields.len() / 2 >= 128 {
            return Err(format!("Line {} has invalid state port pairs", index + 1));
        }
        let mut inputs = BTreeSet::from([*input]);
        let mut outputs = BTreeSet::from([*output]);
        let mut feedback = Vec::new();
        for pair in state_fields.chunks_exact(2) {
            if !inputs.insert(pair[0]) || !outputs.insert(pair[1]) {
                return Err(format!("Line {} repeats a port name", index + 1));
            }
            feedback.push((pair[0], pair[1]));
        }
        if cards.last() != Some(device) {
            if cards.contains(device) {
                return Err(format!("Line {} reenters card {device}", index + 1));
            }
            cards.push(*device);
        }
        stages.push(StageSpec {
            device,
            directory: base.join(directory),
            first_core,
            input,
            output,
            feedback,
            feeds: Vec::new(),
        });
    }
    if cards.len() != CARD_COUNT {
        return Err(format!(
            "Expected {CARD_COUNT} consecutive card ranges, got {}",
            cards.len()
        ));
    }
    Ok(stages)
}

fn execute(
    stages: &[StageSpec<'_>],
    graphs: &[Graph],
    samples: &[u8],
) -> Result<Execution, String> {
    let ports = stages
        .iter()
        .zip(graphs)
        .enumerate()
        .map(|(index, (stage, graph))| {
            let result = (|| {
                let mut feedback = Vec::new();
                for (input, output) in &stage.feedback {
                    let input = graph.bind_port(input, false)?;
                    let output = graph.bind_port(output, true)?;
                    input.zero()?;
                    feedback.push((input, output));
                }
                let mut feeds = Vec::new();
                for (name, path) in &stage.feeds {
                    let port = graph.bind_row(name, false)?;
                    let rows = fs::read(path)
                        .map_err(|error| format!("Read input {}: {error}", path.display()))?;
                    feeds.push(Feed { name, port, rows });
                }
                Ok(StagePorts {
                    input: graph.bind_row(stage.input, false)?,
                    output: graph.bind_row(stage.output, true)?,
                    feedback,
                    feeds,
                })
            })();
            result.map_err(|error: String| {
                format!("Stage {} on {}: {error}", index + 1, stage.device)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first_input = &ports[0].input;
    let last_output = &ports[ports.len() - 1].output;
    let input_bytes = first_input.row_bytes();
    if samples.is_empty() || samples.len() % input_bytes != 0 {
        return Err(format!(
            "Input must contain complete {input_bytes}-byte rows"
        ));
    }
    let row_count = samples.len() / input_bytes;
    for (index, stage) in ports.iter().enumerate() {
        for feed in &stage.feeds {
            if row_count.checked_mul(feed.port.row_bytes()) != Some(feed.rows.len()) {
                return Err(format!(
                    "Stage {} input {} must contain {row_count} rows of {} bytes",
                    index + 1,
                    feed.name,
                    feed.port.row_bytes()
                ));
            }
        }
    }
    let output_size = row_count
        .checked_mul(last_output.row_bytes())
        .ok_or("Output size overflow")?;
    let mut results = Vec::new();
    results
        .try_reserve_exact(output_size)
        .map_err(|error| error.to_string())?;
    results.resize(output_size, 0);
    let mut timings: Vec<_> = stages
        .iter()
        .map(|_| StageTiming {
            execution: Duration::ZERO,
            transfer: Duration::ZERO,
            state_commit: Duration::ZERO,
            host_input: Duration::ZERO,
        })
        .collect();

    for (row_index, (row, result)) in samples
        .chunks_exact(input_bytes)
        .zip(results.chunks_exact_mut(last_output.row_bytes()))
        .enumerate()
    {
        let start = Instant::now();
        first_input.write_row(row)?;
        timings[0].host_input += start.elapsed();
        for (index, graph) in graphs.iter().enumerate() {
            for feed in &ports[index].feeds {
                let bytes = feed.port.row_bytes();
                let start = Instant::now();
                feed.port
                    .write_row(&feed.rows[row_index * bytes..(row_index + 1) * bytes])
                    .map_err(|error| format!("Stage {} input {}: {error}", index + 1, feed.name))?;
                timings[index].host_input += start.elapsed();
            }
            let start = Instant::now();
            graph.run().map_err(|error| {
                format!("Stage {} on {}: {error}", index + 1, stages[index].device)
            })?;
            timings[index].execution += start.elapsed();
            for (state_input, state_output) in &ports[index].feedback {
                let start = Instant::now();
                state_output
                    .commit_to(state_input)
                    .map_err(|error| format!("State commit at stage {}: {error}", index + 1))?;
                timings[index].state_commit += start.elapsed();
            }
            if let Some(next) = ports.get(index + 1) {
                let start = Instant::now();
                ports[index]
                    .output
                    .transfer_to(&next.input)
                    .map_err(|error| {
                        format!("Handoff from stage {} to {}: {error}", index + 1, index + 2)
                    })?;
                timings[index].transfer += start.elapsed();
            }
        }
        last_output.read_row(result)?;
    }
    Ok(Execution {
        results,
        timings,
        rows: row_count,
    })
}

fn run(arguments: &[OsString]) -> Result<(), Box<dyn Error>> {
    let [manifest, input, output] = arguments else {
        return Err(USAGE.into());
    };
    let manifest = Path::new(manifest);
    let contents = fs::read_to_string(manifest)?;
    let stages = parse_stages(&contents, manifest.parent().ok_or("Invalid manifest path")?)?;
    let samples = fs::read(input)?;
    let graphs = stages
        .iter()
        .enumerate()
        .map(|(index, stage)| {
            let count = stage.feedback.len() as u32 + 1;
            Graph::open(
                OsStr::new(stage.device),
                &stage.directory,
                count + stage.feeds.len() as u32,
                count,
                stage.first_core,
            )
            .map_err(|error| format!("Open stage {} on {}: {error}", index + 1, stage.device))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let result = execute(&stages, &graphs, &samples);
    let mut release = Ok(());
    for (index, graph) in graphs.into_iter().enumerate().rev() {
        let closed = graph
            .close()
            .map_err(|error| format!("Close stage {}: {error}", index + 1));
        release = release.and(closed);
    }
    let execution = result?;
    release?;

    let mut result_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    result_file.write_all(&execution.results)?;
    result_file.sync_all()?;
    let mut report = io::stdout().lock();
    writeln!(
        report,
        "stage,device,rows,completed_graph_us,handoff_us,state_commit_us,host_input_us"
    )?;
    for (index, (stage, timing)) in stages.iter().zip(&execution.timings).enumerate() {
        writeln!(
            report,
            "{},{},{},{:.3},{:.3},{:.3},{:.3}",
            index + 1,
            stage.device,
            execution.rows,
            timing.execution.as_secs_f64() * 1e6,
            timing.transfer.as_secs_f64() * 1e6,
            timing.state_commit.as_secs_f64() * 1e6,
            timing.host_input.as_secs_f64() * 1e6
        )?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    if arguments.len() == 1 && arguments[0] == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_stages;
    use std::path::Path;

    #[test]
    fn requires_four_contiguous_card_ranges() {
        let stages = "a\tm0\t0\thidden\toutput\na\tm1\t1\thidden\toutput\nb\tm2\t0\thidden\toutput\nc\tm3\t0\thidden\toutput\nd\tm4\t0\thidden\toutput";
        let parsed = parse_stages(stages, Path::new("models")).unwrap();
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[1].directory, Path::new("models/m1"));
        assert_eq!(parsed[1].first_core, 1);
        assert!(parse_stages(&stages.replace("c\tm3", "a\tm3"), Path::new("models")).is_err());
        assert!(parse_stages(&stages.replace("d\tm4", "c\tm4"), Path::new("models")).is_err());
        let stateful = stages.replace(
            "b\tm2\t0\thidden\toutput",
            "b\tm2\t0\thidden\toutput\tprevious\tnext",
        );
        assert_eq!(
            parse_stages(&stateful, Path::new("models")).unwrap()[2].feedback,
            [("previous", "next")]
        );
        let with_feed = stateful.replace("c\tm3", "input\tple\trows.bin\nc\tm3");
        assert_eq!(
            parse_stages(&with_feed, Path::new("models")).unwrap()[2].feeds,
            [("ple", Path::new("models/rows.bin").to_path_buf())]
        );
        assert!(parse_stages(
            &with_feed.replace("input\tple", "input\tprevious"),
            Path::new("models")
        )
        .is_err());
    }
}
