//! Read the compiled Session configuration without changing the active shape or cache.
use super::{Model, Stage};
use crate::runtime::Result;
use crate::sdk::*;

pub(super) fn inspect(stage: &Stage, index: usize, spec: &Model) -> Result<()> {
  let mut llm = rknn3_llm_config::default();
  let mut cores = 0u32;
  let mut shapes = rknn3_shape_config::default();
  stage.query(RKNN3_QUERY_CORE_NUMBER, &mut cores)?;
  stage.query(RKNN3_QUERY_LLM_CONFIG, &mut llm)?;
  stage.query(RKNN3_QUERY_DYNAMIC_SHAPE_CONFIG, &mut shapes)?;
  if cores != 8 || llm.embedding_dim != spec.width || llm.max_ctx_len < spec.capacity as u32 {
    return Err("Unexpected Session core count or geometry".into());
  }
  let count = llm.n_attention_configs;
  if count > RKNN3_MAX_ATTENTION_CONFIG_NUM {
    return Err("Invalid attention configuration count".into());
  }
  println!(
    "stage={index} cores={cores} width={} context={} shapes={} attention_configs={count}",
    llm.embedding_dim, llm.max_ctx_len, shapes.n_shapes
  );
  println!("vocabulary={}", llm.vocab_size);
  // Older packages can expose a single LLM-level cache policy only.
  println!(
    "global dtype={} store={} group={} residual={} host_rope={}",
    llm.kvcache_dtype,
    llm.kvcache_store_method,
    llm.kvcache_group_size,
    llm.kvcache_residual_depth,
    llm.rope_cache_host_storage
  );
  let mut configs = vec![rknn3_attention_config::default(); count as usize];
  if !configs.is_empty() {
    stage.query(RKNN3_QUERY_ATTENTION_CONFIG, configs.as_mut_slice())?;
  }
  for attn in configs {
    let lens = attn
      .kvcache_buffer_lens
      .get(..attn.n_kvcache_buffer_lens as usize)
      .ok_or("Invalid KV length count")?;
    println!(
      "attention={} window={} kv={} dtype={} store={} group={} residual={} page={} lens={lens:?}",
      attn.attention_type,
      attn.sliding_window_size,
      attn.kvcache_buffer_len,
      attn.kvcache_dtype,
      attn.kvcache_store_method,
      attn.kvcache_group_size,
      attn.kvcache_residual_depth,
      attn.tokens_per_page
    );
  }
  // Memory and length groups are returned for the entire model. Only paging
  // takes a single physical core ID as input.
  let mut memory = vec![rknn3_core_mem_size::default(); cores as usize];
  let mut lengths = vec![rknn3_kvcache_len_group_info::default(); cores as usize];
  stage.query(RKNN3_QUERY_CORE_MEM_SIZE, memory.as_mut_slice())?;
  stage.query(RKNN3_QUERY_KVCACHE_LEN_GROUP_INFO, lengths.as_mut_slice())?;
  for core_id in 0..cores as i32 {
    let mem = memory
      .iter()
      .find(|m| m.core_id == core_id)
      .ok_or("Missing core memory")?;
    let groups = lengths
      .iter()
      .find(|g| g.core_id == core_id)
      .ok_or("Missing KV group info")?;
    let mut pages = rknn3_kvcache_page_info {
      core_id,
      ..Default::default()
    };
    stage.query(RKNN3_QUERY_KVCACHE_PAGE_INFO, &mut pages)?;
    let sizes = groups
      .kvcache_sizes
      .get(..groups.n_groups as usize)
      .ok_or("Invalid KV group count")?;
    let caches = pages
      .caches
      .get(..pages.n_cache_types as usize)
      .ok_or("Invalid KV page type count")?;
    println!(
      "core={core_id} weight={} internal={} groups={sizes:?} page_types={}",
      mem.weight_size,
      mem.internal_size,
      caches.len()
    );
    for page in caches {
      println!(
        "cache={} bytes={} max_pages={}",
        page.cache_type, page.page_size, page.max_page_num
      );
    }
  }
  Ok(())
}
