/// Rolling token history for the Qwen4 text n-gram embedding.
///
/// Load the multipliers, head sizes and offsets from the checkpoint buffers.
/// This supports one sequence per instance, with EOS separating segments.
pub struct NgramHistory {
    eos: u32,
    previous: Vec<u32>,
    multipliers: Vec<i64>,
    heads_per_order: usize,
    heads: Vec<(i64, u64)>,
}

pub use crate::runtime::tensor::Bf16Table;

impl NgramHistory {
    pub fn new(
        eos: u32,
        multipliers: Vec<i64>,
        heads_per_order: usize,
        sizes: &[i64],
        offsets: &[u64],
    ) -> Result<Self, String> {
        if multipliers.len() < 2 || heads_per_order == 0 {
            return Err("The n-gram table must have at least one higher-order group".into());
        }
        let order_count = multipliers.len() - 1;
        if order_count.checked_mul(heads_per_order) != Some(sizes.len())
            || sizes.len() != offsets.len()
            || sizes.iter().any(|&size| size <= 0)
        {
            return Err("Invalid n-gram head sizes or offsets".into());
        }
        let mut next_offset = 0u64;
        for (&size, &offset) in sizes.iter().zip(offsets) {
            if offset != next_offset {
                return Err("Invalid n-gram head offset".into());
            }
            next_offset = offset
                .checked_add(size as u64)
                .ok_or("N-gram table row overflow")?;
        }
        Ok(Self {
            eos,
            previous: vec![eos; order_count],
            multipliers,
            heads_per_order,
            heads: sizes.iter().copied().zip(offsets.iter().copied()).collect(),
        })
    }

    pub fn head_count(&self) -> usize {
        self.heads.len()
    }

    pub fn reset(&mut self) {
        self.previous.fill(self.eos);
    }

    /// Return the embedding row for each head and record the current token.
    pub fn push(&mut self, token: u32, rows: &mut [u64]) -> Result<(), String> {
        if rows.len() != self.head_count() {
            return Err(format!("Expected {} n-gram rows", self.head_count()));
        }
        let mut mixed = i64::from(token).wrapping_mul(self.multipliers[0]);
        for (order, (&previous, &multiplier)) in self
            .previous
            .iter()
            .zip(self.multipliers.iter().skip(1))
            .enumerate()
        {
            // PyTorch LongTensor arithmetic wraps before XOR and torch.remainder.
            mixed ^= i64::from(previous).wrapping_mul(multiplier);
            let start = order * self.heads_per_order;
            let end = start + self.heads_per_order;
            for (row, &(size, offset)) in rows[start..end].iter_mut().zip(&self.heads[start..end]) {
                *row = offset + mixed.rem_euclid(size) as u64;
            }
        }
        if token == self.eos {
            self.reset();
        } else {
            self.previous.rotate_right(1);
            self.previous[0] = token;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::NgramHistory;

    #[test]
    fn hashes_each_order_and_clears_history_after_eos() {
        let mut history =
            NgramHistory::new(0, vec![3, 5, 7], 2, &[7, 11, 13, 17], &[0, 7, 18, 31]).unwrap();
        let mut rows = [0; 4];
        history.push(2, &mut rows).unwrap();
        assert_eq!(rows, [6, 13, 24, 37]);
        history.push(4, &mut rows).unwrap();
        assert_eq!(rows, [6, 13, 24, 37]);
        history.push(1, &mut rows).unwrap();
        assert_eq!(rows, [2, 8, 30, 39]);
        history.push(0, &mut rows).unwrap();
        history.push(2, &mut rows).unwrap();
        assert_eq!(rows, [6, 13, 24, 37]);
    }

    #[test]
    fn applies_signed_remainder_after_wrapping_hash() {
        let mut history = NgramHistory::new(0, vec![i64::MAX, 1], 1, &[7], &[0]).unwrap();
        let mut row = [0];
        history.push(2, &mut row).unwrap();
        assert_eq!(row, [5]);
    }
}
