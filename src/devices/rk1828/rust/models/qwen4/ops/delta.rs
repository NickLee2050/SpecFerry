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

#[cfg(test)]
mod tests {
    use super::{DeltaM1, DeltaTeam};

    #[test]
    fn decode_team_preserves_recurrent_state_bits_and_rejects_bad_lengths() {
        assert!(DeltaTeam::for_decode(1).unwrap().is_none());
        assert!(DeltaTeam::for_decode(3).is_err());
        let values = |n: usize| {
            (0..n)
                .map(|i| (i as f32 % 17.0 - 8.0) / 16.0)
                .collect::<Vec<_>>()
        };
        let weights = values(32960);
        let mut input = values(12352);
        let same = |left: &[f32], right: &[f32]| {
            assert_eq!(left.len(), right.len());
            assert!(left
                .iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        };
        for (count, create) in [
            (2, DeltaM1::new as fn(&[f32]) -> Result<DeltaM1, String>),
            (4, DeltaM1::new),
            (4, DeltaM1::qwen35_9b),
        ] {
            let team = DeltaTeam::for_decode(count).unwrap().unwrap();
            let mut original = create(&weights).unwrap();
            let mut candidate = create(&weights).unwrap();
            let mut expected = vec![0.0; 4096];
            let mut actual = vec![42.0; 4096];
            assert!(team.advance(&mut candidate, &[], &mut actual).is_err());
            assert!(actual.iter().all(|&v| v == 42.0));
            for _ in 0..3 {
                input.rotate_left(1);
                original.advance(&input, &mut expected).unwrap();
                team.advance(&mut candidate, &input, &mut actual).unwrap();
                same(&expected, &actual);
                let (taps, recurrent) = original.snapshot().unwrap();
                let (other_taps, other_recurrent) = candidate.snapshot().unwrap();
                same(&taps, &other_taps);
                same(&recurrent, &other_recurrent);
            }
        }
    }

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
