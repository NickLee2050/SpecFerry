//! Qwen4 package adapter and runner selection.
mod assets;
mod block;
mod conversation;
mod diagnostics;
mod early;
mod layers;
mod options;
mod package;
mod pipeline;
mod placement;
mod requests;
mod resident;
mod serial;
mod stage;

use assets::InputAssets;
use options::Options;
use package::{LayerSpec, Package, PLE_BEFORE_LAYER};
use requests::run_requests;
use specferry_rk1828::runtime::Result;
use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::time::Instant;

pub(super) const USAGE: &str = "Usage: specferry_rk1828_qwen4_generate PACKAGE.tsv \
  INPUT_IDS.txt MAX_NEW_TOKENS [REPEATS] [--conversation replay|retain|compare | \
  --independent-prompts] [--verify-conversation NEW_DIR] [--check-inputs]
  [--prefill-m8 DIRECTORY [--prefill-post-m8 \
  DIRECTORY]] [--attention-kv full|ranged]
  [--prefill-pipeline ROWS [--workers-per-card 1|2|4|5] [--core-groups 1|2|4|5] \
    [--compare-pipeline] [--prefix-only]] [--device-rows] [--adjacent-rows | --paired-rows]
  [--trace-request REPEAT NEW_DIR | --snapshot NEW_DIR | --capture-block NEW_DIR | \
    --replay-block DIR [--replay-window ROWS_DIR [--joined-graphs PATCH_DIR]] | \
    --replay-decode IDS]
  [--overlap-ple] [--device-ple-history] [--ranged-hidden] [--prepare-attention] \
    [--overlap-kv] [--delta-threads 1|2|4]
The following options require W8A16, ranged KV, M1 device rows and four or five workers
per card with matching core groups.
--ranged-hidden uploads only the live DeltaNet residual row.
--prepare-attention uploads rotary rows and masks before the current Decode row arrives.
--overlap-kv hands off a Decode row before its KV update. The last stage waits for all commits.
--overlap-ple projects the current n-gram while layer 0 executes.
--device-ple-history exchanges the two PLE state buffers on the same card.
PLE options exclude tracing, block diagnostics and pipeline comparison.
--adjacent-rows passes compatible DeltaNet outputs directly to attention in the same worker.
--paired-rows places both layers on one core for each of the 19 workers after the input stage.
It links adjacent DeltaNet layers and requires five workers per card with M1 device rows.
For a C512 or C2048 single-row paired pipeline with ranged KV and hidden transfers,
--compact-kv-graphs DIR uses layer-NN graphs returning only the new KV at layers 3,7,...,39.
--delta-pair-graphs DIR joins the residual and following projection at layers 4,8,...,36.
A C2048 replacement needs a matching replacement.tsv in addition to the verified graphs.
At C2048, W6 and W8 use separate cores for the final attention layers and join eight DeltaNet
pairs. W4 keeps all nine pairs.
--replay-window checks all 96 prompt and 15 continuation rows on two consecutive C512 pairs.
--joined-graphs substitutes post4-pre5 and current-kv in that diagnostic only.
--delta-threads splits DeltaNet heads during Decode. The count includes the caller (default 1).
Pipeline uses M1 graphs and ranged KV. ROWS is the number of ordered positions per message.
Device rows borrow same-core decoder inputs and outputs. Standard W4A16 and W6A16 ranged KV \
  use a single
prompt, one row per message, device rows and four workers per card on four core groups.
--quantized-pairs opts into W4A16 or W6A16 at C512 and above.
--experimental-w4-pairs keeps the legacy C128 W4A16 path. Both require --paired-rows, \
  --workers-per-card 5,
--attention-kv ranged --prefill-pipeline 1 --device-rows --ranged-hidden --prepare-attention
--overlap-kv --overlap-ple --device-ple-history --delta-threads 4. No retained conversations.
Multiple workers split each ten-layer range onto disjoint cores with one-position handoffs.
Core groups default to the worker count. Use more groups for a matched placement with fewer workers.
Compare runs one message in flight, overlapped, then one in flight with the same resident workers.
Prefix replay uses the first two stages and requires MAX_NEW_TOKENS=0.
Tracing records one repeat per arm. Snapshots require a single diagnostic request.
Block diagnostics capture or replay layers 4–7 of one 96/16 request with four workers per card,
one row per message, ranged KV and device rows. Replay checks 15 forced inputs against capture.
--replay-decode adds a separate reset replay after each request, consuming MAX_NEW_TOKENS-1
fixed IDs. Replay timings and predictions are diagnostics, excluded from output throughput.
--verify-restore replaces generation with a serial W8 C128 state check using 2 to 4 replay IDs.
In conversation mode each nonempty input line provides the token IDs to append for one turn.
--verify-conversation NEW_DIR checks both turn boundaries outside generation timing.
It requires one native W8A16 C128 two-turn compare with the five-worker M1 schedule.
--independent-prompts resets between nonempty input lines. Each line is a separate request.
Append --request-caps N,N,... for independent prompts within the global limit.\nAppend \
  --skip-duplicates to skip identical ID and cap pairs within this batch only.\n\
  MAX_NEW_TOKENS is an upper bound. Generation reports eos, max_new_tokens or capacity.
--check-inputs validates the manifest, requests and input asset dimensions without opening graphs.";
fn run_pipeline(
  package: &Package<'_>,
  root: &Path,
  assets: &InputAssets,
  options: &Options<'_>,
  rows: usize,
  prepare: Instant,
) -> Result<()> {
  let mut stages = if options.paired_rows {
    placement::paired_plan(package)?
  } else {
    placement::plan(package, options.workers_per_card, options.core_groups())?
  };
  if options.prefix {
    stages.truncate(2);
  }
  if !stages[0].range.contains(&PLE_BEFORE_LAYER) {
    return Err("The input stage must contain the PLE layer".into());
  }
  if options.adjacent_rows {
    let pairs = stages
      .iter()
      .filter(|plan| plan.adjacent_rows())
      .map(|plan| {
        let first = plan.range.start;
        format!("{first}-{}", first + 1)
      })
      .collect::<Vec<_>>();
    if pairs.is_empty() {
      return Err("No compatible adjacent layers share a core".into());
    }
    println!("adjacent_rows={}", pairs.join(","));
  }
  pipeline::with_workers(
    stages.len(),
    rows,
    package.policy.capacity(),
    |index, worker| resident::run_worker(package, root, &stages[index], assets, options, worker),
    |pipeline| {
      pipeline.prepare_attention = options.prepare_attention;
      pipeline.overlap_kv = options.overlap_kv;
      println!(
        "precision={} input_tokens={} prepare_s={:.6}",
        package.precision,
        options.turns[0].len(),
        prepare.elapsed().as_secs_f64()
      );
      let attention = package.layers[..stages.last().unwrap().range.end]
        .iter()
        .filter(|spec| matches!(spec, LayerSpec::Attention { .. }))
        .count();
      println!("attention_kv={:?} attention_layers={attention}", options.kv);
      println!("pipeline_stages={} message_rows={rows}", stages.len());
      if options.core_groups() > 1 {
        println!(
          "core_groups={} workers_per_card={}",
          options.core_groups(),
          options.workers_per_card
        );
      }
      let mut reference = None;
      let mut run = |arm: &str, serial: bool| {
        pipeline.set_serial(serial);
        println!("arm={arm}");
        run_requests(pipeline, package.policy, options, arm, &mut reference)
      };
      if options.compare {
        run("before", true)?;
      }
      run("overlap", false)?;
      if options.compare {
        run("after", true)?;
      }
      Ok(())
    },
  )
}

pub(super) fn run(arguments: &[OsString]) -> Result<()> {
  let options = Options::parse(arguments)?;
  let prepare = Instant::now();
  let path = options.manifest;
  let root = path.parent().ok_or("Missing package directory")?;
  let manifest = fs::read_to_string(path)?;
  let package = Package::parse(&manifest)?;
  options.validate_package(&package)?;
  let capacity = package.policy.capacity();
  println!(
    "context_capacity={capacity} max_new_tokens={}",
    options.count
  );
  if options.check_inputs {
    InputAssets::check(root, capacity)?;
    println!(
      "inputs_checked={} precision={} device_graphs=unopened",
      options.turns.len(),
      package.precision
    );
    return Ok(());
  }
  if let Some(dir) = options.verify_conversation {
    fs::DirBuilder::new().mode(0o700).create(dir)?;
    println!("conversation_check=on");
  }
  if options.device_rows {
    println!("decoder_rows=device");
  }
  if options.device_ple_history {
    println!("ple_history=device");
  }
  if let Some(team) = &options.delta_team {
    println!("delta_decode_threads={}", team.threads());
  }
  if options.ranged_hidden {
    println!("delta_hidden_sync=ranged");
  }
  if options.prepare_attention {
    println!("attention_inputs=early");
  }
  if options.overlap_kv {
    println!("attention_commit=after_handoff");
  }
  options
    .diagnostics
    .prepare(options.repeats, options.conversation.is_some())?;
  if options.diagnostics.snapshot.is_some() {
    println!("diagnostic=snapshot timing_excluded=true");
  }
  if let Some(directory) = options.capture {
    fs::create_dir(directory)?;
    println!("diagnostic=block_capture timing_excluded=true");
  }
  if let Some((repeat, _)) = &options.diagnostics.trace {
    println!("trace_repeat={repeat}");
  }
  if let Some(directory) = options.replay {
    return block::replay(directory, &package, root, &options);
  }
  let assets = InputAssets::read(root, capacity)?;
  if let Some(rows) = options.pipeline {
    return run_pipeline(&package, root, &assets, &options, rows, prepare);
  }
  serial::run(&package, root, &assets, &options, prepare)
}
