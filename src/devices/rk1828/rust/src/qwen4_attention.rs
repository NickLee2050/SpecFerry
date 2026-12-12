/// Fixed-capacity FP16 KV storage for the one-token RK1828 attention graph.
///
/// Each returned dense KV tensor holds the previously populated prefix and the
/// new token at the last position. The next graph call reads the prefix from
/// blocked storage while the current token uses that last position as scratch.
pub struct AttentionCache {
    capacity: usize,
    heads: usize,
    head_width: usize,
    lanes: usize,
    occupied: usize,
    keys: Vec<u16>,
    values: Vec<u16>,
    mask: Vec<u16>,
}

// IEEE binary16 representation of -10000, matching the C128 exported graph.
const MASKED: u16 = 0xf0e2;

impl AttentionCache {
    pub fn new(
        capacity: usize,
        heads: usize,
        head_width: usize,
        lanes: usize,
    ) -> Result<Self, String> {
        if capacity < 2 || heads == 0 || heads > lanes || head_width == 0 {
            return Err("Invalid fixed-capacity attention layout".into());
        }
        let mask_words = capacity
            .checked_mul(lanes)
            .ok_or("Attention mask size overflow")?;
        let past_words = (capacity - 1)
            .checked_mul(head_width)
            .and_then(|words| words.checked_mul(lanes))
            .ok_or("Attention cache size overflow")?;
        let mut cache = Self {
            capacity,
            heads,
            head_width,
            lanes,
            occupied: 0,
            keys: vec![0; past_words],
            values: vec![0; past_words],
            mask: vec![0; mask_words],
        };
        cache.reset();
        Ok(cache)
    }

    pub fn reset(&mut self) {
        self.occupied = 0;
        self.keys.fill(0);
        self.values.fill(0);
        self.mask.fill(0);
        for position in 0..self.capacity - 1 {
            self.mask[position * self.lanes] = MASKED;
        }
    }

    pub fn occupied(&self) -> usize {
        self.occupied
    }

    pub fn inputs(&self) -> Result<(&[u16], &[u16], &[u16]), String> {
        if self.occupied == self.capacity {
            return Err("Attention context capacity reached".into());
        }
        Ok((&self.keys, &self.values, &self.mask))
    }

    /// Populate an existing dense NCHW prefix with the same past capacity as the graph.
    pub fn restore_prefix(
        &mut self,
        occupied: usize,
        keys: &[u16],
        values: &[u16],
    ) -> Result<(), String> {
        let past = self.capacity - 1;
        let dense_words = self.heads * past * self.head_width;
        if occupied > past || keys.len() != dense_words || values.len() != dense_words {
            return Err("Unexpected dense attention prefix shape".into());
        }
        self.reset();
        for position in 0..occupied {
            self.copy_position(position, past, position, keys, values);
        }
        self.occupied = occupied;
        Ok(())
    }

    pub fn append(&mut self, present_keys: &[u16], present_values: &[u16]) -> Result<(), String> {
        if self.occupied == self.capacity {
            return Err("Attention context capacity reached".into());
        }
        let words = self
            .heads
            .checked_mul(self.capacity)
            .and_then(|rows| rows.checked_mul(self.head_width))
            .ok_or("Present attention tensor size overflow")?;
        if present_keys.len() != words || present_values.len() != words {
            return Err("Unexpected dense present KV shape".into());
        }
        let scratch = self.capacity - 1;
        if self.occupied < scratch {
            self.copy_position(
                self.occupied,
                self.capacity,
                scratch,
                present_keys,
                present_values,
            );
        }
        self.occupied += 1;
        Ok(())
    }

    fn copy_position(
        &mut self,
        to: usize,
        source_capacity: usize,
        from: usize,
        keys: &[u16],
        values: &[u16],
    ) {
        for head in 0..self.heads {
            let dense_base = (head * source_capacity + from) * self.head_width;
            let blocked_base = to * self.head_width * self.lanes + head;
            for column in 0..self.head_width {
                let dense = dense_base + column;
                let packed = blocked_base + column * self.lanes;
                self.keys[packed] = keys[dense];
                self.values[packed] = values[dense];
            }
        }
        self.mask[to * self.lanes] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{AttentionCache, MASKED};

    #[test]
    fn appends_scratch_to_next_slot_and_leaves_padding_clear() {
        let mut cache = AttentionCache::new(3, 2, 2, 4).unwrap();
        let dense = [0, 0, 0, 0, 11, 12, 0, 0, 0, 0, 21, 22];
        cache.append(&dense, &dense).unwrap();
        let (keys, values, mask) = cache.inputs().unwrap();
        assert_eq!(&keys[..8], &[11, 21, 0, 0, 12, 22, 0, 0]);
        assert_eq!(&keys[8..], &[0; 8]);
        assert_eq!(keys, values);
        assert_eq!(mask, &[0, 0, 0, 0, MASKED, 0, 0, 0, 0, 0, 0, 0]);
        cache.append(&dense, &dense).unwrap();
        cache.append(&dense, &dense).unwrap();
        assert!(cache.inputs().is_err());
        cache.reset();
        assert_eq!(cache.inputs().unwrap().0, &[0; 16]);
    }
}
