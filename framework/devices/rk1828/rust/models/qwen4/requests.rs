//! Common request controls for the serial and pipelined Qwen4 engines.
use super::diagnostics::Event;
use super::{block, Options, Result};
use specferry_rk1828::runtime::generation::{
    retained_positions, Generation, GenerationPolicy, Mode, Phase, StopReason,
};
use specferry_rk1828::runtime::requests::RequestPlan;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub(super) struct Batch {
    pub position: usize,
    pub rows: usize,
    pub phase: Phase,
    pub last: bool,
    pub trace: bool,
    pub queued: Option<Instant>,
}

pub(super) trait Engine {
    fn reset(&mut self) -> Result<()>;
    fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>>;
    fn take_events(&mut self) -> Result<Vec<Event>>;
}

fn generate(
    engine: &mut impl Engine,
    policy: GenerationPolicy<'_>,
    prompt: &[u32],
    mode: Mode<'_>,
    reused: usize,
    trace_file: Option<&Path>,
) -> Result<Generation> {
    let result = policy.run(prompt, mode, reused, |tokens, position, phase| {
        engine.forward(
            tokens,
            Batch {
                position,
                rows: tokens.len(),
                phase,
                last: true,
                trace: trace_file.is_some(),
                queued: None,
            },
        )
    })?;
    if let Some(path) = trace_file {
        Event::write(path, result.started_at, &mut engine.take_events()?)?;
    }
    Ok(result)
}

fn print_generation(repeat: usize, generation: &Generation, reset: Duration) {
    let Generation {
        ids, ttft, wall, ..
    } = generation;
    if ids.is_empty() {
        println!(
            "repeat={repeat} prefix_wall_s={:.6} reset_s={:.6}",
            wall.as_secs_f64(),
            reset.as_secs_f64()
        );
        return;
    }
    println!(
        "repeat={repeat} output_tokens={} ttft_s={:.6} wall_s={:.6} output_tok_s={:.6}",
        ids.len(),
        ttft.as_secs_f64(),
        wall.as_secs_f64(),
        generation.output_rate().unwrap_or_default()
    );
    if let Some(rate) = generation.post_first_rate() {
        println!("post_first_tok_s={rate:.6}");
    }
    println!("reset_s={:.6}", reset.as_secs_f64());
    print!("ids");
    for id in ids {
        print!(" {id}");
    }
    println!();
    println!("stop_reason={}", generation.stop_reason.label());
}

fn run_conversation(
    request: &mut impl Engine,
    policy: GenerationPolicy<'_>,
    turns: &[Vec<u32>],
    count: usize,
    repeat: usize,
    retain: bool,
) -> Result<Vec<Vec<u32>>> {
    let mut prompt = Vec::new();
    let mut history = None;
    let mut outputs = Vec::with_capacity(turns.len());
    let mode = if retain { "retain" } else { "replay" };
    for (index, appended) in turns.iter().enumerate() {
        prompt.extend_from_slice(appended);
        policy.validate(&prompt, Mode::Generate(count))?;
        let use_history = retain && index != 0;
        let start = Instant::now();
        if !use_history {
            request.reset()?;
        }
        let reset = start.elapsed();
        let reused = if use_history {
            retained_positions(history.as_deref(), &prompt)?
        } else {
            0
        };
        let generation = generate(
            request,
            policy,
            &prompt,
            Mode::Generate(count),
            reused,
            None,
        )?;
        println!(
            "conversation={mode} turn={} input_tokens={} reused_tokens={} new_prefill_tokens={}",
            index + 1,
            prompt.len(),
            generation.reused,
            prompt.len() - generation.reused,
        );
        print_generation(repeat, &generation, reset);
        prompt.extend_from_slice(&generation.ids);
        history = Some(prompt.clone());
        outputs.push(generation.ids);
    }
    Ok(outputs)
}

fn independent(
    request: &mut impl Engine,
    policy: GenerationPolicy<'_>,
    prompts: &[Vec<u32>],
    count: usize,
    requests: &RequestPlan,
    repeat: usize,
) -> Result<()> {
    let mut eos = 0;
    let mut capacity = 0;
    let mut limited = 0;
    for (index, prompt, count) in requests.scheduled(prompts, count) {
        let start = Instant::now();
        request.reset()?;
        let reset = start.elapsed();
        let generation = generate(request, policy, prompt, Mode::Generate(count), 0, None)?;
        println!("request={} input_tokens={}", index + 1, prompt.len());
        print_generation(repeat, &generation, reset);
        match generation.stop_reason {
            StopReason::Eos => eos += 1,
            StopReason::Capacity => capacity += 1,
            StopReason::MaxNewTokens => limited += 1,
            _ => return Err("Expected independent autoregressive generation".into()),
        }
    }
    println!(
        "requests={} eos={eos} capacity_stops={capacity} limit_stops={limited}",
        requests.count(prompts.len())
    );
    Ok(())
}

pub(super) fn run_requests(
    request: &mut impl Engine,
    policy: GenerationPolicy<'_>,
    options: &Options<'_>,
    arm: &str,
    reference: &mut Option<Vec<u32>>,
) -> Result<()> {
    let turns = &options.turns;
    let count = options.count;
    for repeat in 1..=options.repeats {
        if options.independent {
            independent(request, policy, turns, count, &options.requests, repeat)?;
            continue;
        }
        if let Some(mode) = options.conversation {
            if mode == "compare" {
                let replay = run_conversation(request, policy, turns, count, repeat, false)?;
                let retained = run_conversation(request, policy, turns, count, repeat, true)?;
                if replay != retained {
                    return Err(
                        "Retained and replay conversation generated different token IDs".into(),
                    );
                }
            } else {
                run_conversation(request, policy, turns, count, repeat, mode == "retain")?;
            }
            continue;
        }
        let reset = Instant::now();
        request.reset()?;
        let reset = reset.elapsed();
        let trace = options.diagnostics.trace_file(repeat, arm);
        let generation = generate(
            request,
            policy,
            &turns[0],
            options.mode(),
            0,
            trace.as_deref(),
        )?;
        print_generation(repeat, &generation, reset);
        if let Some(inputs) = &options.decode_inputs {
            request.reset()?;
            let forced = generate(request, policy, &turns[0], Mode::Forced(inputs), 0, None)?;
            println!(
                "forced_repeat={repeat} steps={} ttft_s={:.6} decode_ms_per_step={:.6} predictions={:?}",
                inputs.len(),
                forced.ttft.as_secs_f64(),
                (forced.wall - forced.ttft).as_secs_f64() * 1000.0 / inputs.len() as f64,
                forced.ids,
            );
        }
        if let Some(directory) = options.capture {
            block::write_tokens(directory, &turns[0], &generation.ids)?;
        }
        if options.compare && !options.prefix {
            if let Some(ids) = reference.as_ref() {
                if *ids != generation.ids {
                    return Err(format!("Generated IDs differ in {arm}, repeat {repeat}").into());
                }
            } else {
                *reference = Some(generation.ids);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::package::{STOP_IDS, VOCAB};
    use super::*;

    #[derive(Default)]
    struct Stub {
        rows: Vec<u32>,
        resets: usize,
    }

    impl Engine for Stub {
        fn reset(&mut self) -> Result<()> {
            self.resets += 1;
            self.rows.clear();
            Ok(())
        }
        fn forward(&mut self, tokens: &[u32], batch: Batch) -> Result<Option<u32>> {
            assert_eq!(batch.position, self.rows.len());
            self.rows.extend_from_slice(tokens);
            Ok(Some(STOP_IDS[0]))
        }
        fn take_events(&mut self) -> Result<Vec<Event>> {
            unreachable!()
        }
    }

    #[test]
    fn replay_consumes_reference_inputs_even_when_predictions_diverge() {
        let mut engine = Stub::default();
        let policy = GenerationPolicy::new(VOCAB, &STOP_IDS, 128).unwrap();
        let prompt = [10, 20];
        let greedy = generate(&mut engine, policy, &prompt, Mode::Generate(3), 0, None).unwrap();
        assert_eq!(greedy.ids, [STOP_IDS[0]]);
        assert_eq!(engine.rows, prompt);
        engine.reset().unwrap();
        let replay = generate(
            &mut engine,
            policy,
            &prompt,
            Mode::Forced(&[30, 40]),
            0,
            None,
        )
        .unwrap();
        assert_eq!(replay.ids, [STOP_IDS[0]; 3]);
        assert_eq!(engine.rows, [10, 20, 30, 40]);
    }

    #[test]
    fn independent_prompts_reset_even_after_an_early_eos() {
        let mut engine = Stub::default();
        let policy = GenerationPolicy::new(VOCAB, &STOP_IDS, 512).unwrap();
        independent(
            &mut engine,
            policy,
            &[vec![9; 96], vec![2; 256], vec![5; 496]],
            256,
            &RequestPlan::default(),
            1,
        )
        .unwrap();
        assert_eq!(engine.resets, 3);
        assert_eq!(engine.rows, vec![5; 496]);
    }
}
