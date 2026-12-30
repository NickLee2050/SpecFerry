//! Pure W6 MoE. Each card owns consecutive decoder layers, including both
//! attention widths. Only completed hidden rows cross the bounded channels.
mod overlap;
mod plan;

use super::super::pipeline::with_chain;
pub use super::history::{CompactHistory, HistoryWindow};
use super::timing::{Detail, Profile};
use super::{
  greedy, open, placement, write_words, BlockTrace, Capture, FixedGraphs, Generation, Graph, Layer,
  Mode, Phase, Result, Rotary, Table, C, FAMILY, FOUR_CARD_ORDER, H, M,
};
use plan::{Part, Plan};
pub use plan::{TailPolicies, TailPolicy};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Owner {
  pub(super) card: usize,
  pub(super) tokens_per_pass: usize,
  pub(super) shared_widths: bool,
  narrow: u32,
  wide: u32,
  head: u32,
  head_card: usize,
  pub(super) context: usize,
  pub(super) history_window: Option<HistoryWindow>,
  pub(super) compact_history: Option<CompactHistory>,
}

impl Owner {
  fn supports_wide(self, rows: usize) -> bool {
    rows == self.tokens_per_pass || (self.shared_widths && rows == 64)
  }

  pub(super) fn core(self, rows: usize) -> u32 {
    if self.supports_wide(rows) {
      self.wide
    } else {
      self.narrow
    }
  }
}

fn layout(text: &str) -> Result<Vec<Owner>> {
  let mut owners = Vec::new();
  let mut heads = [None; 4];
  let mut capacity = None;
  for (i, row) in text.lines().enumerate() {
    let numbers = row
      .split_whitespace()
      .map(str::parse::<u32>)
      .collect::<std::result::Result<Vec<_>, _>>()?;
    let [index, rank, narrow, wide, head, ref extra @ ..] = numbers[..] else {
      return Err("Expected layer, card and three core indices".into());
    };
    let (head_card, context) = match extra {
      [] => (rank as usize, C),
      &[c, n] if c < 4 && n as usize == super::window::LONG => (c as usize, n as usize),
      _ => return Err("Unexpected MoE output card or capacity".into()),
    };
    let card = rank as usize;
    if i != index as usize
      || i >= FAMILY.layer_count()
      || card != placement(i).2
      || narrow.max(wide).max(head) >= 8
      || *capacity.get_or_insert(context) != context
      || *heads[card].get_or_insert((head_card, head)) != (head_card, head)
    {
      return Err(format!("Unsafe or inconsistent MoE owner for layer {i}").into());
    }
    owners.push(Owner {
      card,
      tokens_per_pass: M,
      shared_widths: false,
      narrow,
      wide,
      head,
      head_card,
      context,
      history_window: None,
      compact_history: None,
    });
  }
  if owners.len() != FAMILY.layer_count() {
    return Err("Incomplete MoE owner table".into());
  }
  Ok(owners)
}

struct Block {
  start: Instant,
  position: usize,
  valid: usize,
  hidden: Vec<u16>,
  trace: Option<PathBuf>,
  relay: bool,
  irregular: usize,
  stages: [(u64, u64); 4],
  parts: [u128; 7],
  narrow_end: usize,
  layers: Vec<Detail>,
  overlap: bool,
  next_wide: bool,
}

enum Message {
  Reset,
  Data(Block),
  Finish,
}

pub struct Deployment<'a> {
  pub bank: &'a Path,
  pub base: &'a Path,
  pub fixed: &'a Path,
  pub placement: &'a Path,
  pub depth: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedWidth {
  Fixed64,
  Fixed128,
  Auto,
}

impl SharedWidth {
  fn name(self) -> &'static str {
    match self {
      Self::Fixed64 => "64",
      Self::Fixed128 => "128",
      Self::Auto => "auto",
    }
  }

  /// Never switch the query width inside one sequence. The 64-row graph
  /// has only 384 total slots. Larger requests must keep the 128-row path.
  pub(super) fn select(self, rows: usize) -> Result<usize> {
    match self {
      Self::Fixed64 if rows > super::history::SHORT => {
        Err("Shared M64 only covers a 384-row prompt".into())
      }
      Self::Fixed64 => Ok(64),
      Self::Fixed128 => Ok(M),
      Self::Auto if (64..=super::history::SHORT).contains(&rows) => Ok(64),
      Self::Auto => Ok(M),
    }
  }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
  pub shared_width: Option<SharedWidth>,
  pub tokens_per_pass: usize,
  pub prefill_window: usize,
  pub pipeline_only: bool,
  pub trim_kv: bool,
  pub overlap_tail: bool,
  pub overlap_kv: bool,
  pub phase_times: bool,
  pub history_window: Option<HistoryWindow>,
  pub compact_history: Option<CompactHistory>,
  pub tail_policy: TailPolicy,
  pub compare_tail_policies: Option<TailPolicies>,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      shared_width: None,
      tokens_per_pass: M,
      prefill_window: 3,
      pipeline_only: false,
      trim_kv: false,
      overlap_tail: false,
      overlap_kv: false,
      phase_times: false,
      history_window: None,
      compact_history: None,
      tail_policy: TailPolicy::Exact,
      compare_tail_policies: None,
    }
  }
}

impl Options {
  pub fn validate_width(&self) -> Result<()> {
    if self.shared_width.is_some()
      && (self.tokens_per_pass != M
        || self.history_window != Some(HistoryWindow::Short)
        || self.compact_history != Some(CompactHistory::Both)
        || self.tail_policy != TailPolicy::M1
        || self.compare_tail_policies.is_some())
    {
      return Err("Shared widths require short history, compact ports and M1 tails".into());
    }
    match self.tokens_per_pass {
      M => Ok(()),
      64 if self.history_window == Some(HistoryWindow::Short)
        && self.compact_history == Some(CompactHistory::Both)
        && matches!(self.tail_policy, TailPolicy::Exact | TailPolicy::M1)
        && self.compare_tail_policies.is_none() =>
      {
        Ok(())
      }
      64 => Err("M64 requires short history, compact history on both graphs and M1 tails".into()),
      _ => Err("Expected a MoE block width of 64 or 128".into()),
    }
  }

  fn schedules(self) -> &'static [&'static str] {
    if self.pipeline_only {
      &["pipeline"]
    } else {
      &["relay", "serial", "pipeline"]
    }
  }

  fn policies(&self) -> &[TailPolicy] {
    match &self.compare_tail_policies {
      Some(list) => list.as_slice(),
      None => std::slice::from_ref(&self.tail_policy),
    }
  }

  fn runs(&self) -> impl Iterator<Item = (TailPolicy, &'static str)> + '_ {
    let schedules = self.schedules();
    self
      .policies()
      .iter()
      .flat_map(move |&policy| schedules.iter().map(move |&name| (policy, name)))
  }
}

struct Chain {
  tx: SyncSender<Message>,
  rx: Receiver<Message>,
  words: Table,
  context: usize,
  options: Options,
}

fn check_prefill_window(stages: usize, window: usize) -> Result<()> {
  if !matches!(window, 3 | 4) {
    return Err("Expected a MoE Prefill window of 3 or 4 blocks".into());
  }
  // with_chain has one input slot and one worker plus one output slot per stage.
  // A larger send burst could block the caller before it reads the first reply.
  if window > 1 + 2 * stages {
    return Err("A four-block MoE Prefill window requires at least two stages".into());
  }
  Ok(())
}

#[derive(Default)]
struct Measurements {
  spans: Vec<[(u64, u64); 4]>,
  parts: [u128; 7],
  irregular: usize,
  prompt: usize,
  profile: Option<Profile>,
  origin: Option<Instant>,
  plan: Option<Plan>,
}

// Before a real narrow tail the last wide update is committed. With a full-block prompt
// the last update stays pending until Decode, which may never run if the first ID is EOS.
fn narrow_end(prompt: usize, width: usize) -> usize {
  prompt.saturating_sub(1) / width * width
}

impl Chain {
  fn reset(&self) -> Result<()> {
    self.tx.send(Message::Reset)?;
    if !matches!(self.rx.recv()?, Message::Reset) {
      return Err("Expected confirmation from all MoE stages".into());
    }
    Ok(())
  }

  fn forward(
    &self,
    ids: &[u32],
    pos: usize,
    schedule: &str,
    trace: Option<&Path>,
    timing: &mut Measurements,
  ) -> Result<Vec<u16>> {
    if ids.is_empty() || (pos != 0 && ids.len() != 1) || pos + ids.len() > self.context {
      return Err("Invalid MoE forward range".into());
    }
    let pipeline = schedule == "pipeline";
    // Decide inside the caller's TTFT interval. Forced appends and Decode are always M1.
    let plan = if pos == 0 {
      let mut options = self.options;
      if let Some(strategy) = options.shared_width {
        options.tokens_per_pass = strategy.select(ids.len())?;
      }
      let plan = Plan::new(ids.len(), options);
      if self.options.tail_policy != TailPolicy::Exact {
        timing.plan = Some(plan);
      }
      plan
    } else {
      Plan::new(1, Options::default())
    };
    let wide = timing
      .plan
      .map_or(self.options.tokens_per_pass, |p| p.block_rows);
    let start = if timing.profile.is_some() {
      *timing.origin.get_or_insert_with(Instant::now)
    } else {
      Instant::now()
    };
    let mut dispatched = 0;
    let mut last = Vec::new();
    let blocks = plan.count();
    for received in 0..blocks {
      while dispatched < blocks && dispatched - received < plan.ahead(dispatched, pipeline) {
        let Part {
          offset,
          valid,
          width,
        } = plan.part(dispatched);
        let mut hidden = Vec::with_capacity(width * H);
        for &id in &ids[offset..offset + valid] {
          hidden.extend(self.words.lookup(id)?);
        }
        // Pad only the final causal block using the last real embedding. Neither a
        // prediction nor a future KV update may escape from the padded suffix.
        for _ in valid..width {
          hidden.extend_from_within((valid - 1) * H..valid * H);
        }
        self.tx.send(Message::Data(Block {
          start,
          position: pos + offset,
          valid,
          hidden,
          trace: trace.map(Path::to_path_buf),
          relay: schedule == "relay",
          irregular: 0,
          stages: [(0, 0); 4],
          parts: [0; 7],
          narrow_end: if pipeline && self.options.trim_kv {
            narrow_end(timing.prompt, wide)
          } else {
            0
          },
          layers: Vec::new(),
          overlap: pipeline && self.options.overlap_kv && width == wide,
          next_wide: dispatched + 1 < blocks && plan.part(dispatched + 1).width == wide,
        }))?;
        dispatched += 1;
      }
      let Message::Data(block) = self.rx.recv()? else {
        return Err("Missing completed MoE block".into());
      };
      let Part {
        offset,
        valid,
        width,
      } = plan.part(received);
      if block.position != pos + offset || block.valid != valid || block.hidden.len() != width * H {
        return Err("Out-of-order MoE response".into());
      }
      if let Some(profile) = &mut timing.profile {
        profile.record(
          block.position,
          valid,
          wide,
          timing.prompt,
          &block.layers,
          block.stages,
        );
      }
      timing.irregular += block.irregular;
      if width == wide {
        timing.spans.push(block.stages);
        for (sum, part) in timing.parts.iter_mut().zip(block.parts) {
          *sum += part;
        }
      }
      last = block.hidden;
      last.truncate(valid * H);
    }
    Ok(last)
  }
}

impl Deployment<'_> {
  fn rope(&self, index: usize, context: usize) -> Result<Rotary> {
    let global = index % 6 == 5;
    let name = if global {
      "full_attention.f16"
    } else {
      "sliding_attention.f16"
    };
    let dir = if context == C {
      self.base.join("tables")
    } else {
      self
        .fixed
        .join(if global { "layer-05" } else { "layer-00" })
    };
    Rotary::open(&dir.join(name), if global { 512 } else { 256 }, context)
  }

  pub(super) fn inputs(&self, i: usize) -> Result<(Owner, Rotary)> {
    let o = layout(&std::fs::read_to_string(self.placement)?)?[i];
    Ok((o, self.rope(i, o.context)?))
  }

  pub(super) fn layer(&self, i: usize, o: Owner, dim: usize, inspect: bool) -> Result<Layer> {
    if o.history_window.is_some() {
      return super::history::staged(self, i, dim, o);
    }
    if o.context != C {
      return Layer::windowed(
        self.bank,
        self.fixed,
        i,
        dim,
        (o.card, o.narrow, o.wide),
        inspect,
      );
    }
    let fixed = FixedGraphs {
      root: self.fixed,
      attention: true,
      ffn: false,
    };
    let mut layer = Layer::placed(self.bank, i, dim, (o.card, o.narrow, o.card))?;
    fixed.install_at(&mut layer, i, dim, (o.card, o.wide, o.card))?;
    Ok(layer)
  }

  /// Read a fixed history with one forced append, or generate normally. Loading
  /// and resets are separate from TTFT. A serial pass uses the same contexts.
  pub fn compare(
    &self,
    prompts: &[Vec<u32>],
    audit: Option<&Path>,
    limit: usize,
    prefill_window: usize,
    report: impl FnMut(&Generation, Instant) -> Result<()>,
  ) -> Result<()> {
    self.compare_with_options(
      prompts,
      audit,
      limit,
      Options {
        prefill_window,
        ..Options::default()
      },
      report,
    )
  }

  pub fn compare_with_options(
    &self,
    prompts: &[Vec<u32>],
    audit: Option<&Path>,
    limit: usize,
    options: Options,
    mut report: impl FnMut(&Generation, Instant) -> Result<()>,
  ) -> Result<()> {
    options.validate_width()?;
    let width = options.tokens_per_pass;
    let mut owners = layout(&std::fs::read_to_string(self.placement)?)?;
    if !matches!(self.depth, 1 | 6 | 15 | 30)
      || (audit.is_none() && self.depth != 30)
      || prompts.is_empty()
      || (audit.is_some() && prompts.len() != 1)
    {
      return Err("Expected a supervised 1/6/15/30-layer audit or full generation".into());
    }
    if options.history_window.is_some() && owners[0].context != super::window::LONG {
      return Err("Two-shape MoE history requires C2048".into());
    }
    if options.compact_history.is_some() && (options.history_window.is_none() || self.depth < 6) {
      return Err("Compact MoE history requires a two-shape global layer".into());
    }
    for (index, owner) in owners[..self.depth].iter_mut().enumerate() {
      owner.tokens_per_pass = width;
      owner.shared_widths = options.shared_width.is_some();
      owner.history_window = options.history_window;
      if index % 6 == 5 {
        owner.compact_history = options.compact_history;
      }
    }
    let owners = &owners[..self.depth];
    let count = owners.last().unwrap().card + 1;
    check_prefill_window(count, options.prefill_window)?;
    let context = owners[0].context;
    let compare = options.compare_tail_policies.is_some();
    if compare && options.tail_policy != TailPolicy::Exact {
      return Err("Choose --tail-policy or --compare-tail-policies".into());
    }
    let exact = !compare && options.tail_policy == TailPolicy::Exact;
    if (options.trim_kv || options.overlap_tail || options.overlap_kv || !exact)
      && context != super::window::LONG
    {
      return Err("Staged MoE Prefill changes require the C2048 placement".into());
    }
    let policy = FAMILY.generation_policy(context)?;
    for ids in prompts {
      let keep = ids
        .len()
        .checked_sub(usize::from(audit.is_some()))
        .ok_or("Missing prompt")?;
      // Repacking a sliding window after the first wrap can change FP16 reduction order.
      if width == 64 && keep > 1025 {
        return Err("Standalone M64 is unvalidated after the first sliding window".into());
      }
      if options.shared_width == Some(SharedWidth::Fixed64) && keep > super::history::SHORT {
        return Err("Shared M64 only covers a 384-row prompt".into());
      }
      if keep == 0
        || (exact && keep % width != 0 && !(audit.is_none() && keep > width && keep % width == 1))
        || ids.len() > context
        || ids.iter().any(|&x| x >= FAMILY.vocabulary())
      {
        return Err("Invalid MoE prompt or append".into());
      }
      if let Some(dir) = audit {
        std::fs::create_dir(dir)?;
        write_words(&dir.join("input.u32"), ids, u32::to_le_bytes)?;
        if compare {
          for &tail in options.policies() {
            std::fs::create_dir(dir.join(tail.name()))?;
          }
        }
      } else {
        policy.validate(ids, Mode::Generate(limit))?;
      }
    }
    let setup = Instant::now();
    let tables = self.base.join("tables");
    let local = self.rope(0, context)?;
    let global = self.rope(5, context)?;
    let rope = |i: usize| if i % 6 == 5 { &global } else { &local };
    with_chain(
      count,
      |card, rx, tx, ready| {
        if options.overlap_kv {
          let stage = overlap::Stage {
            deployment: self,
            owners,
            card,
            phase_times: options.phase_times,
            local: &local,
            global: &global,
          };
          return stage.run(rx, tx, ready);
        }
        let mut layers = Vec::new();
        for (i, o) in owners.iter().enumerate().filter(|(_, o)| o.card == card) {
          let dim = rope(i).width;
          let mut layer = self.layer(i, *o, dim, false)?;
          layer.detail = options.phase_times.then(Detail::default);
          layers.push((i, layer));
        }
        ready.send(())?;
        let mut finish = false;
        for mut message in rx {
          match &mut message {
            Message::Reset => {
              for (i, layer) in &mut layers {
                layer.reset(rope(*i).width)?;
              }
            }
            Message::Data(block) => {
              let start = block.start.elapsed().as_micros() as u64;
              let rows = block.hidden.len() / H;
              for (i, layer) in &mut layers {
                let owner = owners[*i];
                let core = owner.core(rows);
                layer.borrow = core == 0 && (!block.relay || rows == 1);
                layer.narrow_end = block.narrow_end;
                let before = layer.irregular_rows;
                let capture = block.trace.as_deref().map(|directory| {
                  Capture::Stages(BlockTrace {
                    directory,
                    layer: *i,
                  })
                });
                layer.step(
                  &mut block.hidden,
                  rope(*i),
                  block.position,
                  block.valid,
                  capture,
                  None,
                )?;
                block.irregular += layer.irregular_rows - before;
                for (p, t) in block.parts.iter_mut().zip(layer.timings) {
                  *p += t;
                }
                if let Some(sample) = layer.detail {
                  block.layers.push(sample);
                }
              }
              block.stages[card] = (start, block.start.elapsed().as_micros() as u64);
            }
            Message::Finish => {
              finish = true;
              break;
            }
          }
          tx.send(message).map_err(|_| "MoE consumer stopped")?;
        }
        for (_, layer) in layers {
          layer.ffn.close()?;
          layer.attention.close()?;
        }
        if finish {
          tx.send(Message::Finish)
            .map_err(|_| "Missing MoE shutdown receiver")?;
        }
        Ok(())
      },
      |tx, rx| {
        let mut chain = Chain {
          tx,
          rx,
          context,
          options,
          words: Table::open(
            &tables.join("embed_tokens.bf16"),
            H,
            FAMILY.vocabulary(),
            (H as f32).sqrt(),
          )?,
        };
        let mut heads = Vec::new();
        if audit.is_none() {
          for shard in 0..FOUR_CARD_ORDER.len() {
            let o = owners
              .iter()
              .find(|o| o.card == shard)
              .ok_or("Missing head owner")?;
            let device = FOUR_CARD_ORDER[o.head_card];
            heads.push(open(
              self.base,
              &format!("head{shard}"),
              device,
              1,
              1,
              o.head,
            )?);
          }
        }
        println!("prepare_s={:.6}", setup.elapsed().as_secs_f64());
        if let Some(strategy) = options.shared_width {
          println!("shared_prefill_width={}", strategy.name());
        }
        if width != M {
          println!("tokens_per_pass={width}");
        }
        if context != C {
          println!("context_capacity={context}");
        }
        if options.prefill_window != 3 {
          println!("prefill_window={}", options.prefill_window);
        }
        if let Some(window) = options.history_window {
          println!("history_window={}", window.name());
        }
        if let Some(compact) = options.compact_history {
          println!("compact_history={}", compact.name());
        }
        if options.tail_policy != TailPolicy::Exact {
          println!("tail_policy={:?}", options.tail_policy);
        }
        if options.pipeline_only
          || options.trim_kv
          || options.overlap_tail
          || options.overlap_kv
          || options.phase_times
        {
          println!(
            "pipeline_only={} trim_kv={} overlap_tail={} overlap_kv={} phase_times={}",
            options.pipeline_only,
            options.trim_kv,
            options.overlap_tail,
            options.overlap_kv,
            options.phase_times
          );
        }
        let refs = heads.iter().collect::<Vec<&Graph>>();
        for (r, ids) in prompts.iter().enumerate() {
          for (tail, schedule) in options.runs() {
            chain.options.tail_policy = tail;
            if compare {
              println!("compare_tail_policy={}", tail.name());
            }
            let rows = ids.len() - usize::from(audit.is_some());
            println!("request={} schedule={schedule} rows={rows}", r + 1);
            let reset = Instant::now();
            chain.reset()?;
            let mut timing = Measurements {
              prompt: if exact { ids.len() } else { rows },
              profile: options.phase_times.then(Profile::default),
              ..Measurements::default()
            };
            if let Some(output) = audit {
              let dir = if compare {
                output.join(tail.name()).join(schedule)
              } else {
                output.join(schedule)
              };
              std::fs::create_dir(&dir)?;
              if exact {
                chain.forward(ids, 0, schedule, Some(&dir), &mut timing)?;
              } else {
                chain.forward(&ids[..rows], 0, schedule, Some(&dir), &mut timing)?;
                chain.forward(&ids[rows..], rows, schedule, Some(&dir), &mut timing)?;
              }
            } else {
              let mut second: Option<Duration> = None;
              let result = policy.run(ids, Mode::Generate(limit), 0, |part, pos, phase| {
                let begin = Instant::now();
                let hidden = chain.forward(part, pos, schedule, None, &mut timing)?;
                let head = (options.phase_times && phase == Phase::Prefill).then(Instant::now);
                let token = greedy(FAMILY, &refs, &hidden[hidden.len() - H..])?;
                if let (Some(start), Some(profile)) = (head, &mut timing.profile) {
                  profile.forward = start - begin;
                  profile.head = start.elapsed();
                }
                if phase == Phase::Decode && pos == ids.len() {
                  second = Some(begin.elapsed());
                }
                Ok(Some(token))
              })?;
              report(&result, reset)?;
              if let Some(elapsed) = second {
                println!("second_token_wait_s={:.6}", elapsed.as_secs_f64());
              }
            }
            println!("irregular_rows={}", timing.irregular);
            if let Some(plan) = timing.plan {
              if options.shared_width.is_some() {
                println!("selected_prefill_width={}", plan.block_rows);
              }
              plan.print(schedule == "pipeline");
            }
            println!("prefill_parts_us={:?}", timing.parts);
            for (block, stages) in timing.spans.iter().enumerate() {
              println!("prefill_block={block} stages_us={:?}", &stages[..count]);
            }
            if let Some(profile) = &timing.profile {
              profile.print(count);
            }
          }
        }
        for head in heads {
          head.close()?;
        }
        chain.tx.send(Message::Finish)?;
        if !matches!(chain.rx.recv()?, Message::Finish) {
          return Err("Missing MoE release confirmation".into());
        }
        Ok(())
      },
    )
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn tail_comparison_reuses_schedule_order_for_each_policy() {
    let mut options = Options::default();
    let original: Vec<_> = options.runs().collect();
    assert_eq!(original.len(), 3);
    assert!(original
      .iter()
      .all(|&(policy, _)| policy == TailPolicy::Exact));
    options.compare_tail_policies = Some("m128,m1,auto".parse().unwrap());
    let all: Vec<_> = options.runs().collect();
    assert_eq!(all.len(), 9);
    for group in all.chunks_exact(3) {
      assert!(group
        .iter()
        .map(|&(_, name)| name)
        .eq(options.schedules().iter().copied()));
      assert!(group.iter().all(|&(policy, _)| policy == group[0].0));
    }
    options.pipeline_only = true;
    let pipeline: Vec<_> = options.runs().collect();
    assert_eq!(
      pipeline,
      [
        (TailPolicy::M128, "pipeline"),
        (TailPolicy::M1, "pipeline"),
        (TailPolicy::Auto, "pipeline"),
      ]
    );
  }

  #[test]
  fn prefill_window_fits_the_active_stages() {
    for depth in [1, 6, 15, 30] {
      let count = placement(depth - 1).2 + 1;
      assert!(check_prefill_window(count, 3).is_ok());
      assert_eq!(check_prefill_window(count, 4).is_ok(), depth >= 15);
      assert!(check_prefill_window(count, 2).is_err());
      assert!(check_prefill_window(count, 5).is_err());
    }
  }

  #[test]
  fn final_wide_commit_depends_on_actual_tail() {
    assert_eq!(narrow_end(128, M), 0);
    assert_eq!(narrow_end(129, M), 128);
    assert_eq!(narrow_end(1025, M), 1024);
    assert_eq!(narrow_end(1920, M), 1792);
    assert_eq!(narrow_end(1921, M), 1920);
    assert_eq!(narrow_end(64, 64), 0);
    assert_eq!(narrow_end(65, 64), 64);
    assert_eq!(narrow_end(1025, 64), 1024);
    assert_eq!(narrow_end(1920, 64), 1856);
    assert_eq!(narrow_end(1921, 64), 1920);
    assert_eq!(
      Options::default().schedules(),
      ["relay", "serial", "pipeline"]
    );
  }

  #[test]
  fn reject_missing_misplaced_or_inconsistent_owners() {
    let text = (0..30)
      .map(|i| format!("{} {} 1 2 3\n", i, placement(i).2))
      .collect::<String>();
    assert_eq!(layout(&text).unwrap().len(), 30);
    let long = text.replace("2 3\n", "2 3 1 2048\n");
    assert_eq!(layout(&long).unwrap()[0].head_card, 1);
    assert!(layout(&long.replacen("2048", "2047", 1)).is_err());
    assert!(layout(&long.replacen(" 1 2048", "", 1)).is_err());
    assert!(layout(&long.replacen(" 1 2048", " 9 2048", 1)).is_err());
    for invalid in [
      text.replacen("0 0 ", "0 1 ", 1),
      text.replacen("1 2 3", "1 2 8", 1),
      text.replacen("1 2 3", "1 2 4", 1),
      text.lines().skip(1).collect::<Vec<_>>().join("\n"),
    ] {
      assert!(layout(&invalid).is_err());
    }
  }
}
