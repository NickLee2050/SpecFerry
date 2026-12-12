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
}

/// Owns a single Qwen4 layer's FP32 DeltaNet state on the host.
pub struct DeltaM1 {
    handle: NonNull<c_void>,
}

impl DeltaM1 {
    /// Read convolution weights, dt_bias, A_log and normalization weights in order.
    pub fn new(weights: &[f32]) -> Result<Self, String> {
        let mut handle = ptr::null_mut();
        call(|error| unsafe {
            specferry_qwen4_delta_open(weights.as_ptr(), weights.len(), &mut handle, error)
        })?;
        let handle =
            NonNull::new(handle).ok_or("Qwen4 DeltaNet bridge returned an empty handle")?;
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

#[cfg(test)]
mod tests {
    use super::DeltaM1;

    #[test]
    fn snapshot_preserves_state_bits_and_is_independent_of_reset() {
        let mut delta = DeltaM1::new(&vec![0.0; 32960]).unwrap();
        let (mut convolution, mut recurrent) = delta.snapshot().unwrap();
        convolution[8191] = -0.0;
        *recurrent.last_mut().unwrap() = 1.25;
        delta.restore(&convolution, &recurrent).unwrap();
        let (taps, state) = delta.snapshot().unwrap();
        delta.reset();
        assert_eq!(taps[8191].to_bits(), (-0.0f32).to_bits());
        assert_eq!(state, recurrent);
        assert_eq!(delta.snapshot().unwrap().1.last(), Some(&0.0));
    }

    #[test]
    fn rejects_incomplete_buffers_before_touching_state() {
        assert!(DeltaM1::new(&[]).is_err());
        let mut delta = DeltaM1::new(&vec![0.0; 32960]).unwrap();
        let mut output = vec![42.0; 4096];
        assert!(delta.restore(&[], &[]).is_err());
        assert!(delta.advance(&[1.0], &mut output).is_err());
        assert!(output.iter().all(|&value| value == 42.0));
        delta.advance(&vec![0.0; 12352], &mut output).unwrap();
        assert!(output.iter().all(|&value| value == 0.0));
        delta.reset();
    }
}
