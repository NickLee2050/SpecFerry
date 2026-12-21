//! Optional limits and exact duplicate screening within one independent greedy batch.
use super::generation::{GenerationPolicy, Mode};
use super::Result;
use std::collections::HashMap;
use std::ffi::OsString;

#[derive(Default)]
pub struct RequestOptions {
    caps: Option<Vec<usize>>,
    skip_duplicates: bool,
}

#[derive(Default)]
pub struct RequestPlan {
    // Empty for legacy invocations. A missing entry within a plan denotes a duplicate.
    limits: Vec<Option<usize>>,
}

impl RequestOptions {
    /// Only consume trailing options, so model-specific positional arguments stay intact.
    pub fn split(mut args: &[OsString]) -> Result<(&[OsString], Self)> {
        let mut options = Self::default();
        loop {
            match args {
                [rest @ .., flag] if flag == "--skip-duplicates" && !options.skip_duplicates => {
                    options.skip_duplicates = true;
                    args = rest;
                }
                [rest @ .., flag, value] if flag == "--request-caps" && options.caps.is_none() => {
                    let text = value
                        .to_str()
                        .ok_or("Expected comma-separated request caps")?;
                    options.caps = Some(
                        text.split(',')
                            .map(str::parse)
                            .collect::<std::result::Result<_, _>>()?,
                    );
                    args = rest;
                }
                _ => return Ok((args, options)),
            }
        }
    }

    pub fn plan(
        self,
        prompts: &[Vec<u32>],
        independent: bool,
        maximum: usize,
    ) -> Result<RequestPlan> {
        if self.caps.is_none() && !self.skip_duplicates {
            return Ok(RequestPlan::default());
        }
        if !independent {
            return Err("Request caps and duplicate screening require independent prompts".into());
        }
        let caps = self.caps.unwrap_or_else(|| vec![maximum; prompts.len()]);
        if caps.len() != prompts.len() || caps.iter().any(|&cap| cap == 0 || cap > maximum) {
            return Err("Provide one positive cap per request within the command limit".into());
        }
        let mut seen = HashMap::new();
        let mut limits = Vec::with_capacity(caps.len());
        for (index, (ids, cap)) in prompts.iter().zip(caps).enumerate() {
            if self.skip_duplicates {
                let first = *seen.entry((ids.as_slice(), cap)).or_insert(index);
                if first != index {
                    println!("skipped_request={} duplicate_of={}", index + 1, first + 1);
                    limits.push(None);
                    continue;
                }
            }
            println!("planned_request={} max_new_tokens={cap}", index + 1);
            limits.push(Some(cap));
        }
        Ok(RequestPlan { limits })
    }
}

impl RequestPlan {
    /// Yield the original zero-based index, prompt and cap. Use the same order for
    /// validation and every repeat so skipped prompts never renumber results.
    pub fn scheduled<'a>(
        &'a self,
        prompts: &'a [Vec<u32>],
        maximum: usize,
    ) -> impl Iterator<Item = (usize, &'a [u32], usize)> + 'a {
        prompts.iter().enumerate().filter_map(move |(index, ids)| {
            self.limit(index, maximum)
                .map(|cap| (index, ids.as_slice(), cap))
        })
    }

    /// Validate every independent generation request before opening device graphs.
    pub fn validate_generation(
        &self,
        prompts: &[Vec<u32>],
        maximum: usize,
        policy: GenerationPolicy<'_>,
    ) -> Result<()> {
        for (_, ids, cap) in self.scheduled(prompts, maximum) {
            policy.validate(ids, Mode::Generate(cap))?;
        }
        Ok(())
    }

    pub fn limit(&self, index: usize, default: usize) -> Option<usize> {
        if self.limits.is_empty() {
            Some(default)
        } else {
            self.limits[index]
        }
    }

    pub fn count(&self, total: usize) -> usize {
        if self.limits.is_empty() {
            total
        } else {
            self.limits.iter().flatten().count()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(args: &str, independent: bool) -> Result<RequestPlan> {
        let flags: Vec<_> = args.split_whitespace().map(OsString::from).collect();
        let (rest, options) = RequestOptions::split(&flags)?;
        assert!(rest.is_empty());
        options.plan(&[vec![1], vec![2], vec![1], vec![1]], independent, 128)
    }

    #[test]
    fn screening_preserves_order_and_distinct_caps() {
        let batch = plan("--request-caps 128,16,128,16 --skip-duplicates", true).unwrap();
        assert_eq!(batch.count(4), 3);
        assert_eq!(
            (0..4).map(|i| batch.limit(i, 128)).collect::<Vec<_>>(),
            [Some(128), Some(16), None, Some(16)]
        );
        assert_eq!(
            plan("--request-caps 16,16,16,16", true).unwrap().count(4),
            4
        );
        assert_eq!(plan("", false).unwrap().limit(1, 64), Some(64));
    }

    #[test]
    fn repeats_keep_original_indices_and_validate_before_execution() {
        let prompts = [vec![1], vec![2], vec![1], vec![1]];
        let batch = plan("--skip-duplicates --request-caps 128,16,128,16", true).unwrap();
        let policy = GenerationPolicy::new(4, &[3], 512).unwrap();
        batch.validate_generation(&prompts, 128, policy).unwrap();
        for _ in 0..2 {
            let scheduled: Vec<_> = batch.scheduled(&prompts, 128).collect();
            assert_eq!(
                scheduled,
                [(0, &[1][..], 128), (1, &[2][..], 16), (3, &[1][..], 16)]
            );
        }
        let invalid = [vec![1], vec![4]];
        let legacy = RequestPlan::default();
        assert!(legacy.validate_generation(&invalid, 16, policy).is_err());
    }

    #[test]
    fn reject_invalid_caps_and_stateful_screening() {
        for caps in ["1,2", "1,1,1,0", "1,1,129,1", "1,,2,3"] {
            assert!(plan(&format!("--request-caps {caps}"), true).is_err());
        }
        assert!(plan("--skip-duplicates", false).is_err());
    }
}
