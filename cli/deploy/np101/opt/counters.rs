//! Derive the expected launches and host transfers from each prompt, independently of timing.
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::Dtype,
  generation::retained_positions,
  opt_plan::{GraphRequest, HistoryMode, KvTransfer, PrefillHead, Projection, Readback, Variant},
  Result,
};

#[derive(Default)]
pub(super) struct Counts {
  prefill: usize,
  decode: usize,
  head: usize,
  capacity: usize,
  reads: usize,
  bytes: usize,
  suffix: usize,
}

impl Counts {
  fn matches(&self, v: &Value) -> bool {
    v["launches"] == self.prefill + self.decode
      && v["prefill_steps"] == self.prefill
      && v["decode_steps"] == self.decode
      && v["head_runs"] == self.head
  }

  pub fn complete(&self, v: &Value) -> bool {
    self.matches(v)
      && v["capacity_checks"] == self.capacity
      && v["capacity_rejections"] == self.capacity
      && v["closed_checks"] == 1
      && v["closed_rejections"] == 1
      && v["diagnostic_reads"] == self.reads
      && v["diagnostic_read_bytes"] == self.bytes
      && v["cache_suffix_matches"] == true
      && v["cache_suffix_checked_bytes"] == self.suffix
  }
}

pub(super) struct Schedule<'a> {
  plan: &'a GraphRequest,
  dtype: Dtype,
  pub total: Counts,
  nbg: bool,
}

impl<'a> Schedule<'a> {
  pub fn new(plan: &'a GraphRequest, dtype: Dtype, init: &Value) -> Self {
    Self {
      plan,
      dtype,
      total: Counts::default(),
      nbg: init["attention_projection_backend"] == "nbg",
    }
  }

  fn reset_uploads(&self) -> usize {
    let o = &self.plan.options;
    if o.variant.kind().is_some() && o.kv_transfer == KvTransfer::DeviceCopy {
      0
    } else {
      self.plan.config.decoder.layers * 2
    }
  }

  pub fn options(&self, init: &Value, v: &Value) -> bool {
    let o = &self.plan.options;
    let d = self.plan.config.decoder;
    let shared = o.variant == Variant::CompiledFullgraph && o.block == 16;
    let prefill = if shared {
      "compiled-attention"
    } else if o.block == 1 {
      "disabled"
    } else {
      "handwritten-attention"
    };
    let projection = &v["attention_projection_backend"];
    let head = &v["head_backend"];
    let backends = match o.variant {
      Variant::CompiledFullgraph => head == "fullgraph-nbg" && projection == "nbg-fullgraph",
      Variant::CompiledDecoder => head == "matmul" && projection == "nbg-decoder",
      Variant::CompiledFfnFinish => {
        let valid = match o.projection_backend {
          Projection::Auto => projection == "nbg" || projection == "fcl",
          explicit => projection == &json!(explicit),
        };
        valid && (head == "nbg" || head == "fcl")
      }
      _ => head == "matmul" && projection == "matmul",
    };
    let fields = json!({
      "schema_version":2,"pack_id":o.pack_id,"variant":o.variant,"decoder_group_size":1,
      "prefill_head_policy":o.prefill_head,"readback_transport":o.readback_transport,
      "prefill_cache_policy":if shared{"shared-input"}else{"independent"},
      "cache_dtype":self.dtype,"prefill_backend":prefill,"token_readback_transport":"mapped",
      "head_backend":head,"attention_projection_backend":projection,"prefill_block":o.block,
      "kv_reset_uploads_per_request":self.reset_uploads(),"capacity":d.capacity,"layers":d.layers,
      "kv_transfer":o.kv_transfer,"graph_layout":"partitioned","history_mode":o.history_mode,
      "cache_readback":o.readback,"cache_first_layer":o.cache_first_layer,
      "cache_last_layer":o.cache_last_layer
    });
    backends
      && Counts::default().matches(init)
      && fields.as_object().is_some_and(|pairs| {
        pairs
          .iter()
          .all(|(k, val)| init.get(k) == Some(val) && v.get(k) == Some(val))
      })
  }

  fn prefix(&self, i: usize, replay: usize) -> Result<usize> {
    let o = &self.plan.options;
    let prompt = &self.plan.requests[i];
    let retained = if o.history_mode == HistoryMode::Reuse && i > 0 {
      let mut prior = self.plan.requests[i - 1].clone();
      prior.extend_from_slice(&self.plan.expected[i - 1]);
      retained_positions(Some(&prior), prompt)?
    } else {
      0
    };
    // The decision to replay depends on measured times, but only a complete M16 replacement
    // of the previous partial block can ever be legal.
    if replay > 0
      && !(o.variant == Variant::CompiledFfnFinish
        && self.nbg
        && o.block == 16
        && o.prefill_head == PrefillHead::LastToken
        && replay == retained % 16
        && prompt.len() - retained >= 16 - replay)
    {
      return Err("Unexpected OPT history replay".into());
    }
    Ok(retained - replay)
  }

  pub fn check(&mut self, row: &Value, i: usize, repeat: usize) -> Result<bool> {
    let c = self.plan.config;
    let d = c.decoder;
    let o = &self.plan.options;
    let full = o.variant == Variant::CompiledFullgraph;
    let compiled = full || o.variant == Variant::CompiledDecoder;
    let mapped = o.kv_transfer == KvTransfer::MappedSlot;
    let replay = usize::try_from(
      row["replayed_prompt_tokens"]
        .as_u64()
        .ok_or("Missing OPT replay count")?,
    )?;
    let start = self.prefix(i, replay)?;
    let n = self.plan.expected[i].len();
    let prompt = self.plan.requests[i].len();
    let consumed = prompt + n - 1;
    let chunks = o.prompt_chunks(prompt - start, start)?;
    let prefill = chunks.iter().filter(|(_, width)| *width > 1).count();
    let decode = chunks.len() - prefill + n - 1;
    let launches = decode + prefill;
    let head = if full {
      decode
    } else if o.prefill_head == PrefillHead::EveryToken {
      launches
    } else {
      n
    };
    let counts = Counts {
      prefill,
      decode,
      head,
      ..Counts::default()
    };
    self.total.prefill += prefill;
    self.total.decode += decode;
    self.total.head += head;
    self.total.capacity += usize::from(consumed == d.capacity);
    let plane = d.hidden * if self.dtype == Dtype::F16 { 2 } else { 4 };
    match o.readback {
      Readback::None => (),
      Readback::Logits => {
        self.total.reads += if full || o.variant == Variant::CompiledFfnFinish {
          1
        } else {
          c.vocabulary.div_ceil(c.block_rows)
        };
        self.total.bytes += c.vocabulary * 2;
      }
      Readback::Kv => {
        let tensors = 2 * (o.cache_last_layer + 1 - o.cache_first_layer);
        self.total.reads += tensors;
        self.total.bytes += tensors * plane * d.capacity;
        self.total.suffix += tensors * plane * (d.capacity - consumed);
      }
    }
    let resets = if (i > 0 || repeat > 0) && o.history_mode == HistoryMode::Reset {
      self.reset_uploads()
    } else {
      0
    };
    let mut uploads = launches + resets;
    let mut bytes = decode * if full { 8 } else { 12 }
      + prefill * (2 * o.block + 1) * 4
      + resets * plane * d.capacity;
    if compiled {
      uploads += decode * (2 + usize::from(full));
      bytes += decode * (d.heads * 8 + d.capacity * 4);
    }
    let mut reads = n;
    let mut read_bytes = n * 4;
    if mapped {
      let transfers = 2 * d.layers * launches;
      let commit = 2 * d.layers * plane * (decode + prefill * o.block);
      uploads += transfers + 2 * prefill;
      bytes += commit + prefill * (4 + d.capacity * o.block * 4);
      reads += transfers;
      read_bytes += commit;
    }
    Ok(
      counts.matches(row)
        && row["prefill_block"] == o.block
        && row["uploads"] == uploads
        && row["upload_bytes"] == bytes
        && row["reads"] == reads
        && row["read_bytes"] == read_bytes,
    )
  }
}
