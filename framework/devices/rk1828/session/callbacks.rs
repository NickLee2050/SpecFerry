use super::*;
use crate::sdk::*;
use std::ffi::c_void;
use std::os::unix::fs::FileExt;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

// With precomputed FP16 rows the SDK still checks for an embedding callback.
// No token table exists for intermediate hidden states.
#[derive(Default)]
pub(super) struct Embedding {
  table: Option<TokenTable>,
  unexpected_lookup: AtomicBool,
}

struct TokenTable {
  file: File,
  vocab: u32,
  stride: usize,
}

impl Embedding {
  pub fn open(path: &Path, vocab: u32, stride: usize) -> Result<Self> {
    let file = File::open(path)?;
    if vocab == 0
      || stride == 0
      || (vocab as u64).checked_mul(stride as u64) != Some(file.metadata()?.len())
    {
      return Err("Invalid embedding table".into());
    }
    Ok(Self {
      table: Some(TokenTable {
        file,
        vocab,
        stride,
      }),
      ..Self::default()
    })
  }

  pub fn register(&self, callbacks: &mut RKLLMCallback) {
    callbacks.embed_callback = Some(lookup);
    callbacks.embed_userdata = std::ptr::from_ref(self).cast_mut().cast();
  }

  pub fn input_type(&self, tensor: &rknn3_llm_tensor) -> Result<rknn3_llm_input_type> {
    match (tensor.embed.is_null(), tensor.tokens.is_null()) {
      (false, true) if tensor.n_tokens > 0 => Ok(RKNN3_LLM_INPUT_EMBED),
      (true, false) if tensor.n_tokens > 0 && self.table.is_some() => Ok(RKNN3_LLM_INPUT_TOKEN),
      _ => Err("Expected FP16 rows or token IDs with an embedding table".into()),
    }
  }

  pub fn check_lookup(&self) -> Result<()> {
    if self.unexpected_lookup.load(Ordering::Relaxed) {
      return Err("Session requested a token lookup for precomputed FP16 rows".into());
    }
    Ok(())
  }

  pub unsafe fn fill(
    &self,
    ids: *const i32,
    count: u64,
    dst: *mut c_void,
    size: u64,
    layer: bool,
  ) -> bool {
    let Some(table) = &self.table else {
      self.unexpected_lookup.store(true, Ordering::Relaxed);
      return false;
    };
    if ids.is_null()
      || dst.is_null()
      || count == 0
      || count > (isize::MAX as u64) / 4
      || size > isize::MAX as u64
      || count.checked_mul(table.stride as u64) != Some(size)
    {
      return false;
    }
    let rows =
      slice::from_raw_parts_mut(dst.cast::<u8>(), size as usize).chunks_exact_mut(table.stride);
    rows
      .zip(slice::from_raw_parts(ids, count as usize))
      .all(|(row, &id)| {
        (id as u32) < table.vocab
          && !(layer && matches!(id, 258880 | 258881))
          && table
            .file
            .read_exact_at(row, id as u64 * table.stride as u64)
            .is_ok()
      })
  }
}

unsafe extern "C" fn lookup(
  user: *mut c_void,
  ids: *mut i32,
  count: u64,
  dst: *mut c_void,
  size: u64,
) -> i32 {
  if !user.is_null() && (&*user.cast::<Embedding>()).fill(ids, count, dst, size, false) {
    0
  } else {
    -1
  }
}

pub(super) struct Observation {
  pub ids: Vec<i32>,
  pub first: Instant,
  pub second: Option<Instant>,
  pub last: Instant,
  pub callbacks: usize,
  pub reported: u64,
  pub hidden: bool,
  pub finish: bool,
  pub at_limit: bool,
  pub failure: Option<&'static str>,
  limit: usize,
}

impl Observation {
  // Both independent and segmented runs use the same unconsumed terminal token.
  pub(super) fn completion(
    &self,
    start: Instant,
    wall: f64,
    stops: &[i32],
    cap: usize,
  ) -> Result<(f64, String, &'static str)> {
    use specferry_inference::metrics::{decode_rate, output_rate};
    use std::fmt::Write as _;
    let count = self.ids.len();
    let first = self
      .first
      .checked_duration_since(start)
      .ok_or("Early callback")?
      .as_secs_f64();
    let rate = output_rate(count, wall).ok_or("Invalid completed generation")?;
    if first <= 0. || first > wall || count > cap || (count > 1 && first == wall) {
      return Err("Invalid Session generation times or output count".into());
    }
    let mut record = format!(
      "repeat=1 output_tokens={count} ttft_s={first:.9} wall_s={wall:.9} output_tok_s={rate:.9}\n"
    );
    if let Some(rate) = decode_rate(count, first, wall) {
      writeln!(record, "post_first_tok_s={rate:.9}")?;
    }
    if let Some(second) = self.second {
      let wait = second
        .checked_duration_since(self.first)
        .ok_or("Out of order callbacks")?;
      writeln!(record, "second_token_wait_s={:.9}", wait.as_secs_f64())?;
    }
    let reason = if stops.contains(self.ids.last().ok_or("Empty Session output")?) {
      "eos"
    } else if count == cap {
      "max_new_tokens"
    } else {
      "unreported"
    };
    Ok((first, record, reason))
  }

  pub fn new(limit: usize) -> Self {
    let now = Instant::now();
    Self {
      ids: Vec::with_capacity(limit),
      first: now,
      second: None,
      last: now,
      callbacks: 0,
      reported: 0,
      hidden: false,
      finish: false,
      at_limit: false,
      failure: None,
      limit,
    }
  }

  pub fn record(&mut self, ids: &[i32]) {
    self.last = Instant::now();
    if self.ids.is_empty() {
      self.first = self.last;
    }
    if self.ids.len() == 1 && !ids.is_empty() {
      self.second = Some(self.last);
    }
    self.ids.extend_from_slice(ids);
  }

  pub unsafe fn reconcile(
    &mut self,
    state: &RKLLMRunState,
    model: &Model,
    input: usize,
  ) -> Result<()> {
    let delivered = self.ids.len() as u64;
    self.reported = state.n_output_tokens;
    if let Some(reason) = self.failure {
      return Err(reason.into());
    }
    if delivered == 0
      || state.n_input_tokens != input as u64
      || state.n_reuse_tokens != 0
      || self.reported > self.limit as u64
      || !(delivered..=delivered + 1).contains(&self.reported)
      || self.ids.iter().any(|&id| id as u32 >= model.vocabulary)
    {
      return Err("Session counters or IDs disagree with request".into());
    }
    self.hidden = self.reported > delivered;
    if !state.output_tokens.is_null() {
      let (ids, extra) = slice::from_raw_parts(state.output_tokens, self.reported as usize)
        .split_at(delivered as usize);
      if ids != self.ids || extra.iter().any(|token| !model.stops.contains(token)) {
        return Err("Session output disagrees with callback IDs".into());
      }
      self.ids.extend_from_slice(extra);
    }
    Ok(())
  }
}

pub(super) unsafe extern "C" fn receive(
  user: *mut c_void,
  packet: *mut RKLLMResult,
  state: LLMCallState,
) -> i32 {
  let Ok(mut result) = (&*user.cast::<Mutex<Observation>>()).lock() else {
    return -1;
  };
  if state == RKLLM_RUN_ERROR {
    result.failure = Some("Session callback reported RKLLM_RUN_ERROR");
  } else if state == RKLLM_RUN_STOP {
    result
      .failure
      .get_or_insert("Session callback reported RKLLM_RUN_STOP");
  }
  result.finish |= state == RKLLM_RUN_FINISH;
  result.at_limit |= state == RKLLM_RUN_MAX_NEW_TOKEN_REACHED;
  if state != RKLLM_RUN_NORMAL || packet.is_null() || (*packet).num_tokens == 0 {
    return 0;
  }
  let count = (*packet).num_tokens as usize;
  if (*packet).num_tokens < 0 || (*packet).token_ids.is_null() {
    result.failure.get_or_insert("Invalid Session token packet");
    return -1;
  }
  if count > result.limit.saturating_sub(result.ids.len()) {
    let reason = if result.limit == 0 {
      "Unexpected token packet on intermediate Session"
    } else {
      "Session callback exceeded the output limit"
    };
    result.failure.get_or_insert(reason);
    return -1;
  }
  result.record(slice::from_raw_parts((*packet).token_ids, count));
  result.callbacks += 1;
  0
}

#[derive(Default)]
pub(super) struct Handoff {
  pub data: Vec<u16>,
  pub expected: usize,
  pub received: bool,
  // Only for an output compiled with a constant adjacent-pair Gather.
  pub adjacent_pair_width: Option<usize>,
}

pub(super) unsafe extern "C" fn capture(
  user: *mut c_void,
  tensors: *mut rknn3_tensor,
  count: u32,
  _: LLMOutputCallbackState,
) -> i32 {
  // A zero-length SDK array need not point at a readable descriptor.
  if count != 1 || user.is_null() {
    return -1;
  }
  let Ok(mut buffer) = (&*user.cast::<Mutex<Handoff>>()).lock() else {
    return -1;
  };
  let Some(tensor) = tensors.as_ref() else {
    return -1;
  };
  let (Some(mem), Some(attr)) = (tensor.mem.as_ref(), tensor.attr.as_ref()) else {
    return -1;
  };
  let n = buffer.expected;
  if mem.virt_addr.is_null()
    || attr.dtype != RKNN3_TENSOR_FLOAT16
    || buffer.received
    || n == 0
    || n > buffer.data.len()
    || (attr.n_elems as usize) < n
    || mem.size < 2 * n as u64
  {
    return -1;
  }
  let src = mem.virt_addr.cast::<u8>();
  let dst = buffer.data.as_mut_ptr().cast::<u8>();
  if let Some(width) = buffer.adjacent_pair_width {
    if width == 0
      || n % width != 0
      || attr.n_dims != 3
      || attr.shape[0] != 1
      || attr.shape[2] as usize != width
    {
      return -1;
    }
    let rows = n / width;
    // The last valid row of an odd prefix is in the next physical slot.
    let slots = rows.next_multiple_of(2);
    if slots > attr.shape[1] as usize
      || slots > attr.n_elems as usize / width
      || slots as u64 > mem.size / 2 / width as u64
    {
      return -1;
    }
    let stride = width * 2;
    for row in 0..rows {
      std::ptr::copy_nonoverlapping(src.add((row ^ 1) * stride), dst.add(row * stride), stride);
    }
  } else {
    std::ptr::copy_nonoverlapping(src, dst, n * 2);
  }
  buffer.received = true;
  0
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn intermediate_callbacks_distinguish_packets_stop_and_error() {
    let result = Mutex::new(Observation::new(0));
    let user = std::ptr::from_ref(&result).cast_mut().cast();
    let mut id = 42;
    let mut packet = RKLLMResult {
      token_ids: &mut id,
      num_tokens: 1,
    };
    let empty = std::ptr::null_mut();
    unsafe {
      assert_eq!(receive(user, empty, RKLLM_RUN_NORMAL), 0);
      assert!(result.lock().unwrap().failure.is_none());
      assert_eq!(receive(user, &mut packet, RKLLM_RUN_NORMAL), -1);
      let reason = result.lock().unwrap().failure.unwrap();
      assert!(reason.contains("Unexpected token"));
      assert_eq!(receive(user, empty, RKLLM_RUN_STOP), 0);
      assert_eq!(result.lock().unwrap().failure, Some(reason));
      *result.lock().unwrap() = Observation::new(0);
      assert_eq!(receive(user, empty, RKLLM_RUN_STOP), 0);
      assert!(result.lock().unwrap().failure.unwrap().contains("RUN_STOP"));
      assert_eq!(receive(user, empty, RKLLM_RUN_ERROR), 0);
      assert!(result
        .lock()
        .unwrap()
        .failure
        .unwrap()
        .contains("RUN_ERROR"));
    }
  }

  #[test]
  fn token_lookup_reads_the_requested_row_and_rejects_unknown_ids() {
    // Cross-built tests run without the source checkout. Use the ELF header as
    // two distinct byte rows of a regular file, without reading the whole binary.
    let path = std::env::current_exe().unwrap();
    let file = File::open(&path).unwrap();
    let vocab = u32::try_from(file.metadata().unwrap().len()).unwrap();
    let mut bytes = [0u8; 2];
    file.read_exact_at(&mut bytes, 0).unwrap();
    assert_ne!(bytes[0], bytes[1]);
    let source = Embedding::open(&path, vocab, 1).unwrap();
    let mut callbacks = RKLLMCallback::default();
    source.register(&mut callbacks);
    let callback = callbacks.embed_callback.unwrap();
    let mut ids = [1, 0];
    let mut output = [0u8; 2];
    let input = rknn3_llm_tensor {
      tokens: ids.as_mut_ptr(),
      n_tokens: 2,
      ..Default::default()
    };
    assert_eq!(source.input_type(&input).unwrap(), RKNN3_LLM_INPUT_TOKEN);
    let read = |tokens: &mut [i32; 2], output: &mut [u8; 2]| unsafe {
      callback(
        callbacks.embed_userdata,
        tokens.as_mut_ptr(),
        2,
        output.as_mut_ptr().cast(),
        2,
      )
    };
    assert_eq!(read(&mut ids, &mut output), 0);
    assert_eq!(output, [bytes[1], bytes[0]]);
    assert_ne!(read(&mut [-1, 0], &mut output), 0);
    assert_ne!(read(&mut [vocab as i32, 0], &mut output), 0);
  }

  #[test]
  fn external_rows_register_but_never_fabricate_embeddings() {
    let source = Embedding::default();
    let mut callbacks = RKLLMCallback::default();
    source.register(&mut callbacks);
    let mut row = [0x3c00u16; 2];
    let mut id = 0;
    let mut input = rknn3_llm_tensor {
      n_tokens: 1,
      embed: row.as_mut_ptr().cast(),
      ..Default::default()
    };
    assert_eq!(source.input_type(&input).unwrap(), RKNN3_LLM_INPUT_EMBED);
    input.tokens = &mut id;
    assert!(source.input_type(&input).is_err());
    input.embed = std::ptr::null_mut();
    assert!(source.input_type(&input).is_err());
    source.check_lookup().unwrap();
    let callback = callbacks.embed_callback.unwrap();
    let status = unsafe {
      callback(
        callbacks.embed_userdata,
        &mut id,
        1,
        row.as_mut_ptr().cast(),
        4,
      )
    };
    assert_ne!(status, 0);
    assert!(source.check_lookup().is_err());
    assert_eq!(row, [0x3c00; 2]);
  }

  #[test]
  fn handoff_copies_only_live_rows_once() {
    let mut source = [1u16, 2, 3];
    let mut mem = rknn3_tensor_mem {
      size: 6,
      virt_addr: source.as_mut_ptr().cast(),
      ..Default::default()
    };
    let mut attr = rknn3_tensor_attr {
      n_elems: 3,
      dtype: RKNN3_TENSOR_FLOAT16,
      ..Default::default()
    };
    let mut output = rknn3_tensor {
      mem: &mut mem,
      attr: &mut attr,
    };
    let mut state = Mutex::new(Handoff {
      data: vec![0; 3],
      expected: 2,
      received: false,
      adjacent_pair_width: None,
    });
    let user = (&mut state as *mut Mutex<Handoff>).cast();
    unsafe {
      assert_eq!(
        capture(user, std::ptr::NonNull::dangling().as_ptr(), 0, 0),
        -1
      );
      assert_eq!(capture(user, &mut output, 1, 0), 0);
      assert_eq!(capture(user, &mut output, 1, 0), -1);
    }
    assert_eq!(state.into_inner().unwrap().data, [1, 2, 0]);
  }

  #[test]
  fn paired_gather_restores_valid_rows_and_requires_the_last_physical_slot() {
    let mut source = [3u16, 4, 1, 2, 0, 0, 5, 6];
    let mut mem = rknn3_tensor_mem {
      size: 16,
      virt_addr: source.as_mut_ptr().cast(),
      ..Default::default()
    };
    let mut attr = rknn3_tensor_attr {
      n_dims: 3,
      n_elems: 8,
      dtype: RKNN3_TENSOR_FLOAT16,
      ..Default::default()
    };
    attr.shape[..3].copy_from_slice(&[1, 4, 2]);
    let mut output = rknn3_tensor {
      mem: &mut mem,
      attr: &mut attr,
    };
    for n in [2, 4, 6] {
      let mut state = Mutex::new(Handoff {
        data: vec![0; 8],
        expected: n,
        adjacent_pair_width: Some(2),
        ..Default::default()
      });
      let user = std::ptr::from_mut(&mut state).cast();
      if n == 6 {
        let mut short = rknn3_tensor_mem {
          size: 12,
          virt_addr: source.as_mut_ptr().cast(),
          ..Default::default()
        };
        let mut truncated = rknn3_tensor {
          mem: &mut short,
          attr: &mut attr,
        };
        assert_eq!(unsafe { capture(user, &mut truncated, 1, 0) }, -1);
      }
      assert_eq!(unsafe { capture(user, &mut output, 1, 0) }, 0);
      assert_eq!(
        state.into_inner().unwrap().data[..n],
        [1, 2, 3, 4, 5, 6][..n]
      );
    }
  }

  #[test]
  fn reported_extra_id_must_be_terminal() {
    let model = qwen::model(PathBuf::new(), 1024, 512);
    let ids = [12, 248046];
    let state = RKLLMRunState {
      n_input_tokens: 3,
      n_output_tokens: 2,
      output_tokens: ids.as_ptr(),
      ..Default::default()
    };
    let mut result = Observation::new(2);
    result.record(&ids[..1]);
    unsafe { result.reconcile(&state, &model, 3) }.unwrap();
    assert_eq!(result.ids, ids);
    assert!(result.hidden);
    let bad = [12, 13];
    let mut state = state;
    state.output_tokens = bad.as_ptr();
    result.ids.pop();
    assert!(unsafe { result.reconcile(&state, &model, 3) }.is_err());
  }
}

#[test]
fn completed_session_uses_first_callback_and_stop_precedence() {
  let mut obs = Observation::new(2);
  let start = Instant::now();
  obs.first = start + std::time::Duration::from_secs(1);
  obs.second = Some(obs.first + std::time::Duration::from_millis(250));
  obs.ids = vec![2, 3];
  let (_, record, reason) = obs.completion(start, 1.5, &[3], 2).unwrap();
  assert_eq!(reason, "eos");
  assert!(record.contains("\npost_first_tok_s=2.000000000\nsecond_token_wait_s=0.250000000\n"));
  assert!(obs.completion(start, 1., &[], 2).is_err());
}
