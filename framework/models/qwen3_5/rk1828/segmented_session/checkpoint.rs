//! Controlled full / previous-turn / restored-full comparison on one rolling checkpoint.
//! A successful cache API call alone does not establish numerical equivalence.
use super::*;
use crate::sdk::*;

pub(super) struct Checkpoint {
  rows: usize,
  max_page_bytes: u64,
}

impl Checkpoint {
  pub(super) fn parse(
    flags: &[OsString],
    prompts: &[Vec<u32>],
    caps: &[usize],
  ) -> Result<Option<Self>> {
    let [flag, rows, limit, bytes] = flags else {
      return Ok(None);
    };
    if flag != "--checkpoint-rows" || limit != "--max-page-bytes" {
      return Err(USAGE.into());
    }
    let rows = positive(rows)?;
    let ([full, prior, again], [first, limit, last]) = (prompts, caps) else {
      return Err("Checkpoint comparison requires full, previous, full".into());
    };
    // Every possible stop of the prior generation must end in the same
    // bucket. No overwritten checkpoint is ever requested.
    if rows % BUCKET != 0
      || rows >= full.len()
      || rows >= prior.len()
      || *first == 0
      || *limit == 0
      || (prior.len() - rows)
        .checked_add(*limit)
        .is_none_or(|n| n > BUCKET)
      || prior[..rows] != full[..rows]
      || full != again
      || first != last
    {
      return Err("Checkpoint inputs do not share the declared last complete bucket".into());
    }
    Ok(Some(Self {
      rows,
      max_page_bytes: positive(bytes)? as u64,
    }))
  }

  fn supports(&self, stage: &Stage, index: usize) -> Result<bool> {
    let mut llm = rknn3_llm_config::default();
    let mut cores = 0u32;
    stage.query(RKNN3_QUERY_CORE_NUMBER, &mut cores)?;
    stage.query(RKNN3_QUERY_LLM_CONFIG, &mut llm)?;
    if cores != 8 || !(1..=RKNN3_MAX_ATTENTION_CONFIG_NUM).contains(&llm.n_attention_configs) {
      return Err("Invalid checkpoint core count or attention configuration".into());
    }
    let mut configs = vec![rknn3_attention_config::default(); llm.n_attention_configs as usize];
    stage.query(RKNN3_QUERY_ATTENTION_CONFIG, configs.as_mut_slice())?;
    for config in configs {
      let align = config.rollback_tokens_align as usize;
      let mrope_id = config.mrope_new_id_name[0] != 0;
      let window = config.sliding_window_size;
      println!(
        "checkpoint_stage={index} rollback_align={align} mrope_id={mrope_id} window={window}"
      );
      if mrope_id
        || window > 0
        || config.attention_type == RKNN3_ATTENTION_TYPE_SLIDING_ATTENTION
        || align > 0 && BUCKET % align != 0
      {
        return Ok(false);
      }
    }
    let mut peak = 0;
    let mut total = 0u64;
    let mut linear = false;
    let mut conv = false;
    for core_id in 0..cores as i32 {
      let mut pages = rknn3_kvcache_page_info {
        core_id,
        ..Default::default()
      };
      stage.query(RKNN3_QUERY_KVCACHE_PAGE_INFO, &mut pages)?;
      let caches = pages
        .caches
        .get(..pages.n_cache_types as usize)
        .ok_or("Invalid page count")?;
      let mut bytes = 0u64;
      for page in caches {
        match page.cache_type as u32 {
          RKNN3_PAGE_CACHE_LINEAR_ATTENTION => linear = true,
          RKNN3_PAGE_CACHE_CONV_STREAMING => conv = true,
          RKNN3_PAGE_CACHE_FULL_ATTENTION | RKNN3_PAGE_CACHE_FULL_RESIDUAL => (),
          _ => return Ok(false),
        }
        let size = page
          .page_size
          .checked_mul(u64::from(page.max_page_num))
          .ok_or("Invalid checkpoint page size")?;
        bytes = bytes
          .checked_add(size)
          .ok_or("Checkpoint page sum overflow")?;
      }
      if bytes == 0 || bytes > self.max_page_bytes {
        println!("checkpoint_stage={index} core={core_id} page_bytes={bytes} unsuitable=1");
        return Ok(false);
      }
      peak = peak.max(bytes);
      total = total
        .checked_add(bytes)
        .ok_or("Total checkpoint bytes overflow")?;
    }
    println!("checkpoint_stage={index} all_page_bytes={total} peak_core_page_bytes={peak}");
    Ok(linear && conv)
  }

  pub(super) fn enable(&self, stages: &[Stage]) -> Result<bool> {
    for (index, stage) in stages.iter().enumerate() {
      if !self.supports(stage, index)? {
        return Ok(false);
      }
    }
    for stage in stages {
      stage.rolling_checkpoint()?;
    }
    Ok(true)
  }

  pub(super) fn restore(&self, stages: &[Stage], history: &mut History) -> Result<Option<f64>> {
    if !history.valid || history.committed.len() / BUCKET != self.rows / BUCKET {
      return Ok(None);
    }
    let start = Instant::now();
    for (i, stage) in stages.iter().enumerate() {
      let actual = stage.restore_checkpoint(self.rows as u32)?;
      println!("restore_stage={i} expected={} actual={actual}", self.rows);
      if actual != self.rows as u64 {
        return Ok(None);
      }
    }
    history.committed.truncate(self.rows);
    Ok(Some(start.elapsed().as_secs_f64()))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_the_latest_shared_complete_bucket_can_be_restored() {
    let flags = ["--checkpoint-rows", "128", "--max-page-bytes", "200"].map(OsString::from);
    let mut prompts = [vec![1; 170], vec![1; 140], vec![1; 170]];
    assert!(Checkpoint::parse(&flags, &prompts, &[1, 116, 1]).is_ok());
    assert!(Checkpoint::parse(&flags, &prompts, &[1, 117, 1]).is_err());
    assert!(Checkpoint::parse(&flags, &prompts, &[1, 1]).is_err());
    assert!(Checkpoint::parse(&flags, &prompts, &[1, 0, 1]).is_err());
    assert!(Checkpoint::parse(&flags, &prompts, &[1, usize::MAX, 1]).is_err());
    prompts[1][127] = 0;
    assert!(Checkpoint::parse(&flags, &prompts, &[1, 1, 1]).is_err());
  }
}
