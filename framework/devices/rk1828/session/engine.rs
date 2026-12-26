use super::*;
use crate::sdk::*;
use callbacks::{capture, lookup, receive, Handoff};
use std::ffi::CString;
use std::io::Read;
use std::ptr::{null, null_mut};
use std::sync::Mutex;

const BUCKET: u32 = 128;

// Keep the previous buffer locked until the next synchronous call returns.
fn forward_chain<'a>(
  count: usize,
  tokens: &mut [u32],
  width: u32,
  mut forward: impl FnMut(usize, rknn3_llm_tensor) -> Result<std::sync::MutexGuard<'a, Handoff>>,
  tail: impl FnOnce(rknn3_llm_tensor) -> Result<()>,
) -> Result<()> {
  let rows = tokens.len();
  if count == 0 || rows == 0 || rows > BUCKET as usize || width == 0 {
    return Err("Invalid Session chain dimensions".into());
  }
  let mut input = rknn3_llm_tensor {
    tokens: tokens.as_mut_ptr().cast(),
    n_tokens: rows as u64,
    ..Default::default()
  };
  let mut live = None;
  for index in 0..count {
    let mut next = forward(index, input)?;
    if !next.received || next.expected != rows * width as usize || next.data.len() < next.expected {
      return Err("Incomplete Session handoff".into());
    }
    input = rknn3_llm_tensor {
      embed: next.data.as_mut_ptr().cast(),
      n_tokens: rows as u64,
      ..Default::default()
    };
    live = Some(next);
  }
  let result = tail(input);
  drop(live);
  result
}

// The SDK takes void* even for shared data. Only Mutex-protected state is mutated.
fn userdata<T>(data: &T) -> *mut std::ffi::c_void {
  (data as *const T).cast_mut().cast()
}

fn check(code: i32, operation: &str) -> Result<()> {
  if code != 0 {
    return Err(format!("{operation} failed with status {code}").into());
  }
  Ok(())
}

fn upload(ctx: rknn3_context, parts: &[PathBuf], expected: u64) -> Result<()> {
  let mut bytes = vec![0u8; 8 << 20];
  let mut offset = 0;
  for part in parts {
    let mut file = File::open(part)?;
    loop {
      let n = file.read(&mut bytes)? as u64;
      if n == 0 {
        break;
      }
      if n > expected - offset {
        return Err("Excess Session weights".into());
      }
      check(
        unsafe { rknn3_load_weight_chunk(ctx, offset, bytes.as_ptr().cast(), n) },
        "weight upload",
      )?;
      offset += n;
    }
  }
  if offset != expected {
    return Err("Incomplete weight transfer".into());
  }
  Ok(())
}

// Stages borrow the package and embedding table. All pointers registered with
// RKNN3 remain stable until session destruction, including on early returns.
pub(super) struct Stage<'a> {
  ctx: rknn3_context,
  handle: *mut rknn3_session,
  memory: *mut rknn3_tensor_mem,
  callbacks: Box<RKLLMCallback>,
  params: Box<rknn3_llm_param>,
  output: Box<rknn3_tensor>,
  attr: Box<rknn3_tensor_attr>,
  indices: Vec<i32>,
  result: Box<Mutex<Observation>>,
  hidden: Box<Mutex<Handoff>>,
  name: Vec<u8>,
  _table: &'a Embedding,
}

impl Drop for Stage<'_> {
  fn drop(&mut self) {
    let _ = self.close();
  }
}

impl<'a> Stage<'a> {
  pub fn close(&mut self) -> Result<()> {
    unsafe {
      let status = if !self.handle.is_null() {
        rknn3_session_destroy(std::mem::replace(&mut self.handle, null_mut()))
      } else {
        0
      };
      let freed = if !self.memory.is_null() {
        rknn3_destroy_mem(self.ctx, std::mem::replace(&mut self.memory, null_mut()))
      } else {
        0
      };
      let destroyed = if self.ctx != 0 {
        rknn3_destroy(std::mem::take(&mut self.ctx))
      } else {
        0
      };
      check(status, "Session destroy")?;
      check(freed, "handoff release")?;
      check(destroyed, "context destroy")
    }
  }

  pub(super) fn load(package: &'a Package, table: &'a Embedding) -> Result<Self> {
    let mut stage = Self {
      ctx: 0,
      handle: null_mut(),
      memory: null_mut(),
      callbacks: Box::default(),
      params: Box::default(),
      output: Box::default(),
      attr: Box::default(),
      indices: Vec::new(),
      result: Box::new(Mutex::new(Observation::new(0))),
      hidden: Box::default(),
      name: Vec::new(),
      _table: table,
    };
    let mut device = CString::new(package.device.as_encoded_bytes())?.into_bytes_with_nul();
    let mut options = rknn3_init_extend {
      device_id: device.as_mut_ptr().cast(),
      ..Default::default()
    };
    let mut config = rknn3_config {
      run_core_mask: 0xff,
      ..Default::default()
    };
    let path = CString::new(package.model.as_os_str().as_encoded_bytes())?;
    let weight = match &package.weights {
      Weights::File(file) => Some(CString::new(file.as_os_str().as_encoded_bytes())?),
      Weights::Stream(..) => None,
    };
    unsafe {
      check(rknn3_init(&mut stage.ctx, &mut options), "rknn3_init")?;
      check(
        rknn3_load_model_from_path(
          stage.ctx,
          path.as_ptr(),
          weight.as_ref().map_or(null(), |w| w.as_ptr()),
        ),
        "model load",
      )?;
      check(rknn3_model_init(stage.ctx, &mut config), "model init")?;
    }
    if let Weights::Stream(parts, total) = &package.weights {
      upload(stage.ctx, parts, *total)?;
    }
    Ok(stage)
  }

  pub fn open(
    spec: &Model,
    package: &'a Package,
    table: &'a Embedding,
    segmented: bool,
    front: bool,
  ) -> Result<Self> {
    let mut stage = Self::load(package, table)?;
    // Local Qwen exports name the logits "output". Older packages use "logits".
    let mut output = rknn3_tensor_attr::default();
    stage.query(RKNN3_QUERY_OUTPUT_ATTR, &mut output)?;
    stage.name = match inputs::name(&output) {
      b"output" => b"output\0".to_vec(),
      b"logits" if !segmented && package.external.is_none() => b"logits\0".to_vec(),
      _ => return Err("Unexpected Session output name".into()),
    };
    let mut params = rknn3_llm_param {
      logits_name: stage.name.as_mut_ptr().cast(),
      max_context_len: spec.capacity as i32,
      ..Default::default()
    };
    params.sampling_param.top_k = 1;
    params.sampling_param.top_p = 1.;
    params.sampling_param.temperature = 1.;
    params.sampling_param.repeat_penalty = 1.;
    params.vocab_info.vocab_size = spec.vocabulary as i32;
    params.vocab_info.n_special_eos_id = spec.stops.len() as i32;
    params.vocab_info.special_eos_id[..spec.stops.len()].copy_from_slice(spec.stops);
    params.vocab_info.linefeed_id = spec.linefeed;
    let mut callbacks = RKLLMCallback {
      result_callback: Some(receive),
      result_userdata: userdata(&*stage.result),
      embed_callback: Some(lookup),
      embed_userdata: userdata(table),
      ..Default::default()
    };
    if spec.capacity > 512 {
      let mut geometry = rknn3_llm_config::default();
      stage.query(RKNN3_QUERY_LLM_CONFIG, &mut geometry)?;
      let external = package.external.is_some();
      if geometry.embedding_dim != spec.width
        || (geometry.rope_cache_host_storage != 0) != external
        || (geometry.max_ctx_len as usize) < spec.capacity
        || ((segmented || external) && geometry.max_ctx_len as usize != spec.capacity)
        || ((!segmented || spec.bos.is_some()) && geometry.vocab_size != spec.vocabulary)
      {
        return Err("Unexpected Session configuration".into());
      }
    }
    if let Some(inputs) = &package.external {
      stage.indices = inputs.ports(&stage)?;
      callbacks.input_tensors_index = stage.indices.as_mut_ptr();
      callbacks.n_input_tensors = stage.indices.len() as u32;
      callbacks.input_callback = Some(inputs::supply);
      callbacks.input_userdata = userdata(inputs);
    }
    if let Some(bos) = spec.bos {
      params.vocab_info.n_special_bos_id = 1;
      params.vocab_info.special_bos_id[0] = bos;
    }
    if front {
      stage.bind_output(spec.width, &mut callbacks)?;
    }
    unsafe {
      *stage.params = params;
      *stage.callbacks = callbacks;
      stage.handle = rknn3_session_init(stage.ctx, &mut *stage.params, 1);
      if stage.handle.is_null() {
        return Err("Session init failed".into());
      }
      check(
        rknn3_session_set_callback(stage.handle, &mut *stage.callbacks),
        "set Session callbacks",
      )?;
    }
    Ok(stage)
  }

  pub(super) fn query<T: ?Sized>(&self, cmd: rknn3_query_cmd, out: &mut T) -> Result<()> {
    check(
      unsafe {
        rknn3_query(
          self.ctx,
          cmd,
          (out as *mut T).cast(),
          std::mem::size_of_val(out) as u64,
        )
      },
      "Session query",
    )
  }

  fn bind_output(&mut self, width: u32, callbacks: &mut RKLLMCallback) -> Result<()> {
    let mut out = rknn3_tensor_attr::default();
    self.query(RKNN3_QUERY_OUTPUT_ATTR, &mut out)?;
    let rows = out.shape[1];
    if !matches!(rows, 16 | BUCKET)
      || out.dtype != RKNN3_TENSOR_FLOAT16
      || out.n_dims != 3
      || out.shape[..3] != [1, rows, width]
      || out.aligned_size != u64::from(rows * width * 2)
    {
      return Err("Expected contiguous FP16 hidden output".into());
    }
    self.memory = unsafe {
      rknn3_create_mem(
        self.ctx,
        out.aligned_size,
        out.core_id,
        RKNN3_FLAG_MEMORY_CACHEABLE,
      )
    };
    if self.memory.is_null() {
      return Err("Cannot allocate segment output".into());
    }
    *self.attr = out;
    self.output.mem = self.memory;
    self.output.attr = &mut *self.attr;
    self
      .hidden
      .lock()
      .unwrap()
      .data
      .resize((rows * width) as usize, 0);
    callbacks.output_tensors = &mut *self.output;
    callbacks.n_output_tensors = 1;
    callbacks.output_callback = Some(capture);
    callbacks.output_userdata = userdata(&*self.hidden);
    Ok(())
  }

  pub(super) fn bucket(&self) -> usize {
    self.attr.shape[1] as usize
  }

  pub fn prepare(&self, limit: usize) {
    *self.result.lock().unwrap() = Observation::new(limit);
  }
  pub fn reset(&self) -> Result<()> {
    check(
      unsafe {
        rknn3_session_clear_kvcache(
          self.handle,
          RKNN3_KVCACHE_CLEAR_ALL,
          &mut Default::default(),
        )
      },
      "Session reset",
    )
  }

  fn run(&self, tensor: rknn3_llm_tensor, options: &mut rknn3_llm_infer_param) -> Result<()> {
    let mut input = rknn3_llm_input::default();
    input.input_type = if tensor.embed.is_null() {
      RKNN3_LLM_INPUT_TOKEN
    } else {
      RKNN3_LLM_INPUT_EMBED
    };
    input.__bindgen_anon_1.llm_input = tensor;
    check(
      unsafe { rknn3_session_run(self.handle, &mut input, 1, options) },
      "Session run",
    )
  }

  fn state(&self) -> Result<RKLLMRunState> {
    let mut state = RKLLMRunState::default();
    check(
      unsafe { rknn3_session_query_state(self.handle, &mut state) },
      "Session state",
    )?;
    Ok(state)
  }

  fn take_result(&self) -> Observation {
    std::mem::replace(&mut *self.result.lock().unwrap(), Observation::new(0))
  }

  pub fn independent(
    &self,
    spec: &Model,
    prompt: &mut [u32],
    limit: usize,
  ) -> Result<(Observation, Instant, f64)> {
    let input = rknn3_llm_tensor {
      tokens: prompt.as_mut_ptr().cast(),
      n_tokens: prompt.len() as u64,
      ..Default::default()
    };
    let mut options = rknn3_llm_infer_param {
      max_new_tokens: limit as i32,
      ..Default::default()
    };
    let start = Instant::now();
    self.run(input, &mut options)?;
    let wall = start.elapsed().as_secs_f64();
    let mut result = self.take_result();
    unsafe {
      result.reconcile(&self.state()?, spec, prompt.len())?;
    }
    Ok((result, start, wall))
  }

  pub(super) fn forward(
    &self,
    input: rknn3_llm_tensor,
    width: u32,
  ) -> Result<std::sync::MutexGuard<'_, Handoff>> {
    {
      let mut hidden = self.hidden.lock().unwrap();
      hidden.expected = input.n_tokens as usize * width as usize;
      hidden.received = false;
      if hidden.expected == 0 || hidden.expected > hidden.data.len() {
        return Err("Invalid segment input length".into());
      }
    }
    let mut options = rknn3_llm_infer_param {
      keep_history: 1,
      max_new_tokens: 1,
      prefill_only: true,
      disable_sampling: true,
      ..Default::default()
    };
    self.run(input, &mut options)?;
    if self.result.lock().unwrap().failed {
      return Err("Intermediate Session failed or sampled".into());
    }
    let hidden = self.hidden.lock().unwrap();
    if !hidden.received {
      return Err("Missing segment output".into());
    }
    Ok(hidden)
  }

  // Diagnostic only. Replay a single full bucket and capture each boundary.
  // With reference inputs, replace each previous output before the consumer runs.
  pub(super) fn trace_bucket(
    &self,
    heads: &[Self],
    spec: &Model,
    tokens: &mut [u32],
    references: Option<&mut [Vec<u16>]>,
    output: &Path,
  ) -> Result<()> {
    let len = tokens.len() * spec.width as usize;
    if tokens.len() != BUCKET as usize
      || references
        .as_ref()
        .is_some_and(|r| r.len() != heads.len() || r.iter().any(|x| x.len() != len))
    {
      return Err("Invalid diagnostic inputs".into());
    }
    let mut references = references;
    self.prepare(1);
    forward_chain(
      heads.len(),
      tokens,
      spec.width,
      |i, input| {
        let mut hidden = heads[i].forward(input, spec.width)?;
        let data = &mut hidden.data[..len];
        if data.iter().any(|x| x & 0x7c00 == 0x7c00) {
          return Err("Nonfinite intermediate state".into());
        }
        let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        File::create_new(output.join(format!("seg{i}.f16")))?.write_all(&bytes)?;
        if let Some(rows) = &mut references {
          data.copy_from_slice(&rows[i]);
        }
        Ok(hidden)
      },
      |input| {
        self.run(
          input,
          &mut rknn3_llm_infer_param {
            keep_history: 1,
            max_new_tokens: 1,
            prefill_only: true,
            disable_sampling: false,
            ..Default::default()
          },
        )
      },
    )?;
    let result = self.take_result();
    if result.failed || result.ids.len() != 1 {
      return Err("Expected one diagnostic output".into());
    }
    println!("trace={} first_id={}", output.display(), result.ids[0]);
    Ok(())
  }

  pub fn segmented(
    &self,
    heads: &[Self],
    spec: &Model,
    prompt: &mut [u32],
    limit: usize,
    trace: Option<(usize, &mut [Vec<u16>])>,
  ) -> Result<(Observation, Instant, f64)> {
    let (chunk, mut capture) = match trace {
      Some((n, states)) if (1..=BUCKET as usize).contains(&n) && states.len() == heads.len() => {
        (n, Some(states))
      }
      Some(_) => return Err("Invalid chunk trace geometry".into()),
      None => (BUCKET as usize, None),
    };
    let mut offset = 0;
    let mut previous = 0;
    let prompt_len = prompt.len();
    let mut count = 0;
    let start = Instant::now();
    while count < limit {
      let tokens = if offset < prompt.len() {
        let rows = (prompt.len() - offset).min(chunk);
        &mut prompt[offset..offset + rows]
      } else {
        std::slice::from_mut(&mut previous)
      };
      offset += tokens.len();
      let sampling = offset >= prompt_len;
      let mut options = rknn3_llm_infer_param {
        keep_history: 1,
        max_new_tokens: 1,
        prefill_only: true,
        disable_sampling: !sampling,
        ..Default::default()
      };
      forward_chain(
        heads.len(),
        tokens,
        spec.width,
        |index, input| {
          let state = heads[index].forward(input, spec.width)?;
          if let Some(states) = capture.as_mut().filter(|_| count == 0) {
            let data = &state.data[..state.expected];
            if data.iter().any(|v| v & 0x7c00 == 0x7c00) {
              return Err("Nonfinite prompt state".into());
            }
            states[index].extend_from_slice(data);
          }
          Ok(state)
        },
        |input| self.run(input, &mut options),
      )?;
      let mut result = self.result.lock().unwrap();
      if sampling && count == result.ids.len() && !result.failed {
        let state = self.state()?;
        if state.n_output_tokens == 1 && !state.output_tokens.is_null() {
          let last = unsafe { *state.output_tokens };
          if spec.stops.contains(&last) {
            result.hidden = true;
            result.record(&[last]);
          }
        }
      }
      count += sampling as usize;
      if result.failed || result.ids.len() != count {
        return Err("Unexpected segment output count".into());
      }
      if let Some(&id) = result.ids.last() {
        if id as u32 >= spec.vocabulary {
          return Err("Invalid segment token".into());
        }
        if spec.stops.contains(&id) {
          break;
        }
        previous = id as u32;
      }
    }
    let wall = start.elapsed().as_secs_f64();
    Ok((self.take_result(), start, wall))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn segmented_rows_keep_the_previous_buffer_live() {
    let buffers: Vec<_> = (0..3).map(|_| Mutex::new(Handoff::default())).collect();
    for count in [1, 3] {
      for rows in [128, 1, 64, 1] {
        let mut tokens = vec![7; rows];
        let ptr = tokens.as_mut_ptr().cast();
        forward_chain(
          count,
          &mut tokens,
          2816,
          |i, input| {
            assert_eq!(input.n_tokens as usize, rows);
            if i == 0 {
              assert_eq!(input.tokens, ptr);
              assert!(input.embed.is_null());
            } else {
              assert!(input.tokens.is_null() && buffers[i - 1].try_lock().is_err());
              assert_eq!(
                unsafe { *input.embed.cast::<u16>().add(rows * 2816 - 1) },
                i as u16
              );
            }
            let mut b = buffers[i].lock().unwrap();
            b.data = vec![(i + 1) as u16; rows * 2816];
            b.received = true;
            b.expected = rows * 2816;
            Ok(b)
          },
          |input| {
            assert!(input.tokens.is_null() && buffers[count - 1].try_lock().is_err());
            assert_eq!(input.n_tokens as usize, rows);
            assert_eq!(
              unsafe { *input.embed.cast::<u16>().add(rows * 2816 - 1) },
              count as u16
            );
            Ok(())
          },
        )
        .unwrap();
        assert!(buffers.iter().all(|b| b.try_lock().is_ok()));
      }
    }
    let empty = Mutex::new(Handoff::default());
    assert!(forward_chain(
      3,
      &mut [1],
      2816,
      |_, _| Ok(empty.lock().unwrap()),
      |_| panic!()
    )
    .is_err());
  }
}
