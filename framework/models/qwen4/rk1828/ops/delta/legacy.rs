use crate::bridge::call;
use std::ffi::{c_char, c_int, c_void};
use std::ptr::{self, NonNull};

extern "C" {
  fn specferry_qwen4_delta_open(
    weights: *const f32,
    count: usize,
    model: *mut *mut c_void,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen35_9b_delta_open(
    weights: *const f32,
    count: usize,
    model: *mut *mut c_void,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_reset(model: *mut c_void);
  fn specferry_qwen4_delta_restore(
    model: *mut c_void,
    convolution: *const f32,
    convolution_count: usize,
    recurrent: *const f32,
    recurrent_count: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_snapshot(
    model: *const c_void,
    convolution: *mut f32,
    convolution_count: usize,
    recurrent: *mut f32,
    recurrent_count: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_advance(
    model: *mut c_void,
    projection: *const f32,
    projection_count: usize,
    output: *mut f32,
    output_count: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_close(model: *mut c_void);
  fn specferry_qwen4_delta_team_open(
    threads: usize,
    team: *mut *mut c_void,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_team_advance(
    team: *mut c_void,
    model: *mut c_void,
    projection: *const f32,
    projection_count: usize,
    output: *mut f32,
    output_count: usize,
    error: *mut c_char,
  ) -> c_int;
  fn specferry_qwen4_delta_team_close(team: *mut c_void);
}

/// One bounded host team shared by the stages of a single Decode stream.
pub struct DeltaTeam {
  handle: NonNull<c_void>,
  threads: usize,
}

// SAFETY: C++ serializes access to its task slot and rejects concurrent submissions.
// Every task borrows a distinct, exclusively held layer and returns before its buffers
// can be reused. Rust keeps the team alive until all stage borrows have ended.
unsafe impl Sync for DeltaTeam {}

impl DeltaTeam {
  /// The caller participates. A single thread uses the original path without a team.
  pub fn for_decode(threads: usize) -> Result<Option<Self>, String> {
    if threads == 1 {
      return Ok(None);
    }
    let mut handle = ptr::null_mut();
    call(|error| unsafe { specferry_qwen4_delta_team_open(threads, &mut handle, error) })?;
    let handle = NonNull::new(handle).ok_or("Missing Qwen4 DeltaNet team")?;
    Ok(Some(Self { handle, threads }))
  }

  pub fn threads(&self) -> usize {
    self.threads
  }

  pub(crate) fn advance(
    &self,
    layer: &mut DeltaM1,
    projection: &[f32],
    output: &mut [f32],
  ) -> Result<(), String> {
    call(|error| unsafe {
      specferry_qwen4_delta_team_advance(
        self.handle.as_ptr(),
        layer.handle.as_ptr(),
        projection.as_ptr(),
        projection.len(),
        output.as_mut_ptr(),
        output.len(),
        error,
      )
    })
  }
}

impl Drop for DeltaTeam {
  fn drop(&mut self) {
    unsafe { specferry_qwen4_delta_team_close(self.handle.as_ptr()) }
  }
}

/// Owns a single layer's FP32 DeltaNet state on the host.
pub struct DeltaM1 {
  handle: NonNull<c_void>,
}

impl DeltaM1 {
  /// Read convolution weights, dt_bias, A_log and normalization weights in order.
  pub fn new(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, specferry_qwen4_delta_open)
  }

  pub fn qwen35_9b(weights: &[f32]) -> Result<Self, String> {
    Self::open(weights, specferry_qwen35_9b_delta_open)
  }

  fn open(
    weights: &[f32],
    create: unsafe extern "C" fn(*const f32, usize, *mut *mut c_void, *mut c_char) -> c_int,
  ) -> Result<Self, String> {
    let mut handle = ptr::null_mut();
    call(|error| unsafe { create(weights.as_ptr(), weights.len(), &mut handle, error) })?;
    let handle = NonNull::new(handle).ok_or("DeltaNet bridge returned an empty handle")?;
    Ok(Self { handle })
  }

  pub fn reset(&mut self) {
    unsafe { specferry_qwen4_delta_reset(self.handle.as_ptr()) }
  }

  pub fn restore(&mut self, convolution: &[f32], recurrent: &[f32]) -> Result<(), String> {
    call(|error| unsafe {
      specferry_qwen4_delta_restore(
        self.handle.as_ptr(),
        convolution.as_ptr(),
        convolution.len(),
        recurrent.as_ptr(),
        recurrent.len(),
        error,
      )
    })
  }

  /// Copy all FP32 convolution taps and all 32 recurrent matrices for diagnostics.
  pub fn snapshot(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut convolution = vec![0.0; 8192 * 4];
    let mut recurrent = vec![0.0; 32 * 128 * 128];
    // The bridge checks both lengths and copies without retaining pointers.
    call(|error| unsafe {
      specferry_qwen4_delta_snapshot(
        self.handle.as_ptr(),
        convolution.as_mut_ptr(),
        convolution.len(),
        recurrent.as_mut_ptr(),
        recurrent.len(),
        error,
      )
    })?;
    Ok((convolution, recurrent))
  }

  /// Consume Q, K, V, output gate, A and B projections and write the result
  /// preceding the device output projection. The slices stay owned by Rust.
  pub fn advance(&mut self, projection: &[f32], output: &mut [f32]) -> Result<(), String> {
    call(|error| unsafe {
      specferry_qwen4_delta_advance(
        self.handle.as_ptr(),
        projection.as_ptr(),
        projection.len(),
        output.as_mut_ptr(),
        output.len(),
        error,
      )
    })
  }
}

impl Drop for DeltaM1 {
  fn drop(&mut self) {
    unsafe { specferry_qwen4_delta_close(self.handle.as_ptr()) }
  }
}
