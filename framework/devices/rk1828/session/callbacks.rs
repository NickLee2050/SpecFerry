use super::*;
use crate::sdk::*;
use std::ffi::c_void;
use std::os::unix::fs::FileExt;
use std::slice;
use std::sync::Mutex;

pub(super) struct Embedding {
  file: File,
  vocab: u32,
  stride: usize,
}

impl Embedding {
  pub fn open(path: &Path, vocab: u32, stride: usize) -> Result<Self> {
    let file = File::open(path)?;
    if file.metadata()?.len() != vocab as u64 * stride as u64 {
      return Err("Invalid embedding table".into());
    }
    Ok(Self {
      file,
      vocab,
      stride,
    })
  }

  pub unsafe fn fill(
    &self,
    ids: *const i32,
    count: u64,
    dst: *mut c_void,
    size: u64,
    layer: bool,
  ) -> bool {
    if ids.is_null()
      || dst.is_null()
      || size > isize::MAX as u64
      || count.checked_mul(self.stride as u64) != Some(size)
    {
      return false;
    }
    let rows =
      slice::from_raw_parts_mut(dst.cast::<u8>(), size as usize).chunks_exact_mut(self.stride);
    rows
      .zip(slice::from_raw_parts(ids, count as usize))
      .all(|(row, &id)| {
        (id as u32) < self.vocab
          && !(layer && matches!(id, 258880 | 258881))
          && self
            .file
            .read_exact_at(row, id as u64 * self.stride as u64)
            .is_ok()
      })
  }
}

pub(super) unsafe extern "C" fn lookup(
  user: *mut c_void,
  ids: *mut i32,
  count: u64,
  dst: *mut c_void,
  size: u64,
) -> i32 {
  if (&*user.cast::<Embedding>()).fill(ids, count, dst, size, false) {
    0
  } else {
    -1
  }
}

pub(super) struct Observation {
  pub ids: Vec<i32>,
  pub first: Instant,
  pub last: Instant,
  pub callbacks: usize,
  pub reported: u64,
  pub hidden: bool,
  pub finish: bool,
  pub at_limit: bool,
  pub failed: bool,
  limit: usize,
}

impl Observation {
  pub fn new(limit: usize) -> Self {
    let now = Instant::now();
    Self {
      ids: Vec::with_capacity(limit),
      first: now,
      last: now,
      callbacks: 0,
      reported: 0,
      hidden: false,
      finish: false,
      at_limit: false,
      failed: false,
      limit,
    }
  }

  pub fn record(&mut self, ids: &[i32]) {
    self.last = Instant::now();
    if self.ids.is_empty() {
      self.first = self.last;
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
    if self.failed
      || delivered == 0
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
  result.failed |= matches!(state, RKLLM_RUN_ERROR | RKLLM_RUN_STOP);
  result.finish |= state == RKLLM_RUN_FINISH;
  result.at_limit |= state == RKLLM_RUN_MAX_NEW_TOKEN_REACHED;
  if state != RKLLM_RUN_NORMAL || packet.is_null() || (*packet).num_tokens == 0 {
    return 0;
  }
  let count = (*packet).num_tokens as usize;
  if (*packet).token_ids.is_null() || count > result.limit.saturating_sub(result.ids.len()) {
    result.failed = true;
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
    || attr.n_elems < n as u32
    || mem.size < 2 * n as u64
  {
    return -1;
  }
  std::ptr::copy_nonoverlapping(
    mem.virt_addr.cast::<u8>(),
    buffer.data.as_mut_ptr().cast(),
    n * 2,
  );
  buffer.received = true;
  0
}

#[cfg(test)]
mod tests {
  use super::*;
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
