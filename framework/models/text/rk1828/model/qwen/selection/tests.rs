use super::*;
use crate::runtime::generation::{Phase, StopReason};

const BANK: &[usize] = &[1, 32, 64, 128];
const COST: Order = Order::Cost {
  widths: BANK,
  shared: false,
  short_history: false,
};

#[test]
fn fresh_sequences_are_legal_for_each_resident_bank() -> Result<()> {
  for widths in [BANK, &[1, 64], &[1, 32, 64], &[1, 64, 128]] {
    for shared in [false, true] {
      for rows in 1..=CAPACITY {
        let d = choose(rows, widths, shared)?;
        let mut position: usize = 0;
        for block in &d.blocks {
          assert!(widths.contains(&block.width));
          assert!(position.is_multiple_of(block.width));
          assert_eq!(block.valid, (rows - position).min(block.width));
          assert!(position % BOUNDARY + block.valid <= BOUNDARY);
          position += block.valid;
        }
        assert_eq!(position, rows);
        assert!(d.best_us <= d.estimated_us && d.estimated_us <= d.fixed_us);
        if d.estimated_us < d.fixed_us {
          assert_eq!(d.estimated_us, d.best_us);
          assert!(d.best_us + margin(d.fixed_us) < d.fixed_us);
        }
      }
    }
  }
  Ok(())
}

#[test]
fn only_qualified_shapes_and_context_are_admitted() {
  for widths in [&[1, 8, 64], &[1, 16, 64], &[1, 32, 128], &[1, 64, 64]] {
    assert!(choose(13, widths, false).is_err());
  }
  assert!(choose(0, BANK, false).is_err());
  assert!(choose(CAPACITY + 1, BANK, true).is_err());
  for (prompt, capacity) in [(&[0][..], 512), (&[u32::MAX][..], CAPACITY)] {
    assert!(plan(
      None,
      None,
      HistoryMode::Reset,
      prompt,
      capacity,
      COST,
      CheckpointPolicy::default()
    )
    .is_err());
  }
}

#[test]
fn account_for_fill_switches_and_the_fixed_fallback() -> Result<()> {
  let short = choose(13, BANK, false)?;
  assert_eq!(
    short.blocks,
    [Block {
      width: 32,
      valid: 13
    }]
  );
  assert_eq!(choose(13, &[1, 64], false)?.blocks[0].width, 64);
  assert_eq!(choose(1, BANK, false)?.blocks, [Block::SINGLE]);
  for rows in [81, 384, 657, 1920, 2047] {
    let local = choose(rows, BANK, false)?;
    let shared = choose(rows, BANK, true)?;
    assert!(local.blocks.iter().all(|block| block.width == 64));
    assert!(shared.estimated_us < local.estimated_us);
    if rows == 81 {
      assert!(local.best_us < local.fixed_us);
      assert_eq!(local.estimated_us, local.fixed_us);
    }
  }
  Ok(())
}

#[test]
fn short_prefix_can_fill_the_shared_pipeline_with_consecutive_quarters() -> Result<()> {
  let short = choose(81, BANK, true)?;
  assert_eq!(short.blocks.len(), 3);
  assert!(short.blocks.iter().all(|b| b.width == 32));
  assert_eq!(short.blocks[2].valid, 17);
  let long = choose(657, BANK, true)?;
  assert!(long.blocks.iter().all(|b| b.width == 64));
  let restored =
    Request::new(145, BANK, true, Some(CheckpointPolicy::new(64, 4)?))?.select(64, true)?;
  assert_eq!(restored.reused, 64);
  assert_eq!(restored.blocks.iter().map(|b| b.valid).sum::<usize>(), 81);
  assert!(restored.blocks.iter().all(|b| b.width == 32));
  Ok(())
}

#[test]
fn short_history_prices_the_expansion_and_preserves_the_capacity_guard() -> Result<()> {
  let quarter = choose_request(257, BANK, true, true)?;
  assert!(quarter.blocks.iter().all(|b| b.width == 32));
  assert_eq!(quarter.blocks.last().unwrap().valid, 1);
  assert!(quarter.estimated_us + margin(quarter.fixed_us) < quarter.fixed_us);
  let service = |position| Request::window_service(position, 64, 64, 64);
  assert!(service(448) > service(512) && service(512) > service(384));
  for rows in [1, 32, 64, 257, 384, 449, 512, 657, 1920, 2047, 2048] {
    let d = choose_request(rows, BANK, true, true)?;
    let mut pos = 0;
    for block in d.blocks {
      assert_eq!(pos % block.width, 0);
      assert!(block.width == 64 || block.width == 1 || pos + 2 * block.width <= CAPACITY);
      pos += block.valid;
    }
    assert_eq!(pos, rows);
  }
  Ok(())
}

fn prefix(length: usize, fixed: bool) -> Result<History> {
  let prompt = vec![4; length];
  let request = Request::new(length, BANK, false, Some(CheckpointPolicy::default()))?;
  let blocks = request.blocks(0, FIXED).collect();
  if fixed {
    History::completed(&prompt, &[], blocks, StopReason::Prefix, true)
  } else {
    History::completed(&prompt, &[9], blocks, StopReason::MaxNewTokens, false)
  }
}

fn retain(prior: History, point: usize, prompt: &[u32]) -> Result<(Plan, bool, Decision)> {
  let (p, restore, d) = plan(
    Some(prior),
    Some(point),
    HistoryMode::Retain,
    prompt,
    CAPACITY,
    COST,
    CheckpointPolicy::default(),
  )?;
  Ok((p, restore, d.unwrap()))
}

#[test]
fn template_changes_require_an_exact_recoverable_prefix() -> Result<()> {
  let mut prompt = [4; 476];
  prompt[447] = 5;
  let (mut p, restore, d) = retain(prefix(451, false)?, 384, &prompt)?;
  assert!(restore && d.restore);
  assert_eq!(p.reused, 384);
  assert_eq!(p.first, 6);
  assert_eq!(&p.blocks[p.first..], d.blocks);
  let mut starts = Vec::new();
  p.consume(&prompt[384..], 384, Phase::Prefill, |pos, _, _, _| {
    starts.push(pos);
    Ok(())
  })?;
  assert_eq!(starts, [384, 448]);
  assert_eq!(p.committed, 476);
  assert!(retain(prefix(451, true)?, 384, &prompt).is_err());
  prompt[0] = 5;
  let (p, restore, _) = retain(prefix(451, false)?, 384, &prompt)?;
  assert!(!restore);
  assert_eq!((p.status, p.reused), ("template_changed", 0));
  Ok(())
}

#[test]
fn short_intact_suffix_can_keep_state_and_the_pending_prediction() -> Result<()> {
  let mut prompt = [4; 258];
  prompt[251] = 9;
  let (mut p, restore, d) = retain(prefix(251, false)?, 128, &prompt)?;
  assert!(!restore && !d.restore);
  assert_eq!(p.reused, 251);
  assert_eq!(d.blocks, [Block::SINGLE; 7]);
  assert!(d.estimated_us + margin(d.fixed_us) < d.fixed_us);
  p.consume(
    &prompt[251..],
    251,
    Phase::Prefill,
    |pos, input, width, _| {
      assert_eq!(width, 1);
      assert_eq!(input, [prompt[pos]]);
      Ok(())
    },
  )?;
  assert!(retain(prefix(251, false)?, 127, &prompt).is_err());
  let (p, restore, _) = retain(prefix(160, true)?, 128, &[4; 258])?;
  assert!(restore && p.fixed);
  assert_eq!(p.reused, 128);
  Ok(())
}

#[test]
fn recompute_preserves_recorded_widths_and_padding() -> Result<()> {
  let prior = prefix(139, true)?;
  let saved = prior.blocks.clone();
  let (p, restore, d) = plan(
    Some(prior),
    Some(128),
    HistoryMode::Recompute,
    &[4; 261],
    CAPACITY,
    COST,
    CheckpointPolicy::default(),
  )?;
  let d = d.unwrap();
  assert!(!restore);
  assert_eq!(p.status, "recomputed");
  assert_eq!((p.reused, p.first), (0, 0));
  assert_eq!(&p.blocks[..saved.len()], saved);
  assert_eq!(d.blocks, p.blocks);
  assert_eq!(d.fixed_us, d.estimated_us);
  Ok(())
}

#[test]
fn checkpoint_policy_preserves_the_default_and_the_fixed_control() -> Result<()> {
  for (block, suffix) in [(0, 4), (32, 4), (64, 0), (128, 129)] {
    assert!(CheckpointPolicy::new(block, suffix).is_err());
  }
  let closer = CheckpointPolicy::new(64, 4)?;
  for rows in [
    1, 2, 4, 32, 33, 34, 64, 65, 66, 67, 68, 127, 128, 129, 130, 193, 451, 476, 2047,
  ] {
    let prompt = vec![4; rows];
    assert_eq!(
      CheckpointPolicy::default().boundary(rows),
      Plan::checkpoint_rows(&prompt, 128)
    );
    for order in [FIXED, Order::Quarter] {
      let mut old = Plan::new(None, HistoryMode::Reset, &prompt, 128, 2, CAPACITY)?;
      old.split_prompt(order);
      let (p, restore, d) = plan(
        None,
        None,
        HistoryMode::Reset,
        &prompt,
        CAPACITY,
        order,
        closer,
      )?;
      assert!(!restore && d.is_none());
      assert_eq!(p.blocks, old.blocks);
    }
  }
  assert_eq!(closer.boundary(451), 384);
  assert_eq!(closer.boundary(476), 448);
  Ok(())
}

#[test]
fn fixed_quarters_keep_pending_predictions_and_replay_original_padding() -> Result<()> {
  let policy = CheckpointPolicy::new(64, 4)?;
  let prompt = [4; 127];
  let (initial, _, _) = plan(
    None,
    None,
    HistoryMode::Reset,
    &prompt,
    CAPACITY,
    Order::Quarter,
    policy,
  )?;
  let full = Block {
    width: 32,
    valid: 32,
  };
  assert_eq!(
    initial.blocks,
    [
      full,
      full,
      full,
      Block {
        width: 32,
        valid: 31
      }
    ]
  );
  for end in [257, 258] {
    let mut tokens = vec![4; end];
    tokens[127] = 9;
    for mode in [HistoryMode::Retain, HistoryMode::Recompute] {
      let previous = History::completed(
        &prompt,
        &[9],
        initial.blocks.clone(),
        StopReason::MaxNewTokens,
        false,
      )?;
      let (mut p, restore, decision) = plan(
        Some(previous),
        Some(64),
        mode,
        &tokens,
        CAPACITY,
        Order::Quarter,
        policy,
      )?;
      assert!(!restore && decision.is_none());
      assert_eq!(p.reused, if mode == HistoryMode::Retain { 127 } else { 0 });
      assert_eq!(&p.blocks[..4], initial.blocks);
      assert_eq!(p.blocks[4], Block::SINGLE);
      assert_eq!(&p.blocks[5..9], &[full; 4]);
      assert_eq!(&p.blocks[9..], vec![Block::SINGLE; end - 256]);
      let start = p.reused;
      p.consume(
        &tokens[start..],
        start,
        Phase::Prefill,
        |pos, ids, width, ranged| {
          assert_eq!(pos % width, 0);
          assert_eq!(ids, &tokens[pos..pos + ids.len()]);
          assert_eq!(ranged, !matches!(pos, 0 | 127 | 128 | 256));
          Ok(())
        },
      )?;
      assert_eq!(p.committed, end);
    }
  }
  Ok(())
}

#[test]
fn checkpoint_at_half_a_chunk_uses_absolute_positions() -> Result<()> {
  let closer = CheckpointPolicy::new(64, 4)?;
  for order in [COST, FIXED] {
    let mut prompt = [4; 609];
    prompt[472] = 5;
    let (mut p, restore, _) = plan(
      Some(prefix(476, false)?),
      Some(448),
      HistoryMode::Retain,
      &prompt,
      CAPACITY,
      order,
      closer,
    )?;
    assert!(restore);
    assert_eq!(p.reused, 448);
    let mut starts = vec![];
    p.consume(
      &prompt[448..],
      448,
      Phase::Prefill,
      |pos, input, width, _| {
        assert!(pos.is_multiple_of(width));
        starts.push((pos, width, input.len()));
        Ok(())
      },
    )?;
    assert_eq!(starts, [(448, 64, 64), (512, 64, 64), (576, 64, 33)]);
    assert_eq!(p.committed, 609);
  }
  let r = Request::new(609, BANK, false, Some(closer))?;
  // Reject a malformed sequence even when the proposed M128 starts aligned.
  for start in [448, 512] {
    let bad = [Block {
      width: 128,
      valid: (609 - start).min(128),
    }];
    assert!(r.estimate(start, true, false, bad.into_iter()).is_none());
  }
  let middle = Request::new(482, BANK, false, Some(closer))?;
  let widths: Vec<_> = middle
    .blocks(64, Order::Pipeline)
    .map(|b| b.width)
    .collect();
  assert_eq!(widths, [64, 128, 128, 64, 64]);
  assert!(middle
    .estimate(64, true, false, middle.blocks(64, Order::Pipeline))
    .is_some());
  Ok(())
}

#[test]
fn reset_keeps_only_the_shape_binding_for_costs() -> Result<()> {
  let (p, restore, d) = plan(
    Some(prefix(128, true)?),
    Some(64),
    HistoryMode::Reset,
    &[5; 13],
    CAPACITY,
    COST,
    CheckpointPolicy::new(64, 4)?,
  )?;
  let d = d.unwrap();
  assert_eq!(
    (p.status, p.reused, d.reused, d.bound_width),
    ("reset", 0, 0, 64)
  );
  assert!(!restore && !p.fixed);
  assert_eq!(d.blocks[0].width, 32);
  assert!(d.estimated_us > choose(13, BANK, false)?.estimated_us);
  Ok(())
}
