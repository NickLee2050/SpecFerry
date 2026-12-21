//! Offline C512 check. Compare a four-row packed prefix with the actual M1 host cache.
//! The next key/value pair is recorded, not computed. No RKNN3 device is opened.
#[path = "../../../framework/devices/rk1828/rust/runtime/kv.rs"]
mod kv;

use kv::AttentionCache;
use std::env;
use std::fs;
use std::path::Path;

const CAPACITY: usize = 512;
const HEADS: usize = 2;
const WIDTH: usize = 256;
const LANES: usize = 16;
const BLOCK: usize = 4;
const STRIDE: usize = (CAPACITY - 1) * WIDTH;

fn read(dir: &Path, n: usize, port: &str) -> Result<Vec<u16>, String> {
    let path = dir.join(format!("{n}-{port}.f16"));
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() != 2 * HEADS * STRIDE {
        return Err(format!("Invalid tensor length in {}", path.display()));
    }
    let data: Vec<_> = bytes
        .chunks_exact(2)
        .map(|x| u16::from_le_bytes([x[0], x[1]]))
        .collect();
    if data.iter().any(|v| v & 0x7c00 == 0x7c00) {
        return Err(format!("Nonfinite tensor in {}", path.display()));
    }
    Ok(data)
}

fn check(dir: &Path, prompt: usize, width: usize) -> Result<(), String> {
    let n = prompt / width * width;
    let keys = read(dir, n, "k")?;
    let values = read(dir, n, "v")?;
    let mut cache = AttentionCache::new(CAPACITY, HEADS, WIDTH, LANES)?;
    cache.restore_prefix(n, &keys, &values)?;
    let (k, v, mask) = cache.inputs()?;
    for (dense, target) in [(&keys, k), (&values, v)] {
        // Recreate the four-row source's stripes, then copy only live rows to a clean M1 bank.
        let mut packed = vec![0; (CAPACITY - BLOCK) * WIDTH * LANES];
        let mut restored = vec![0; target.len()];
        for start in (0..n).step_by(BLOCK) {
            for head in 0..HEADS {
                for j in start * WIDTH..(start + BLOCK) * WIDTH {
                    packed[j * LANES + head] = dense[head * STRIDE + j];
                }
            }
        }
        let live = n * WIDTH * LANES;
        restored[..live].copy_from_slice(&packed[..live]);
        if restored != target
            || dense
                .chunks_exact(STRIDE)
                .any(|h| h[n * WIDTH..].iter().any(|&x| x != 0))
        {
            return Err("Packed prefix or unused history differs".into());
        }
    }
    for (i, row) in mask.chunks_exact(LANES).enumerate() {
        let hidden = (n..CAPACITY - 1).contains(&i);
        if row[0] != if hidden { 0xf0e2 } else { 0 } || row[1..].iter().any(|&x| x != 0) {
            return Err(format!("Incorrect visibility at position {i}"));
        }
    }
    // Carry any M1 remainder and the first continuation through the real append path.
    let mut scratch: [Vec<u16>; 2] =
        std::array::from_fn(|_| vec![0; HEADS * cache.capacity() * WIDTH]);
    for end in [prompt, prompt + 1] {
        let expected = (read(dir, end, "k")?, read(dir, end, "v")?);
        for pos in cache.occupied()..end {
            for (src, dst) in [&expected.0, &expected.1].into_iter().zip(&mut scratch) {
                for head in 0..HEADS {
                    let i = head * STRIDE + pos * WIDTH;
                    dst[cache.present_row(head)].copy_from_slice(&src[i..i + WIDTH]);
                }
            }
            cache.append(&scratch[0], &scratch[1])?;
        }
        if cache.occupied() != end || cache.snapshot_prefix()? != expected {
            return Err(format!("History differs at length {end}"));
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let root = args
        .next()
        .ok_or("Expected a released M4 or M8 replay directory")?;
    let root = Path::new(&root);
    if args.next().is_some()
        || !root.join("pass").is_file()
        || !root.join("released").is_file()
        || root.join("halt").exists()
    {
        return Err("Require one completed, released replay directory without a hold".into());
    }
    let settings = fs::read_to_string(root.join("settings")).map_err(|e| e.to_string())?;
    let width = match settings
        .lines()
        .find_map(|s| s.strip_prefix("WIDTH_VARIANT="))
    {
        Some("4") => 4,
        Some("8") => 8,
        _ => return Err("Expected recorded projection width 4 or 8".into()),
    };
    for (name, n) in [
        ("dinner", 96),
        ("64", 64),
        ("93", 93),
        ("192", 192),
        ("384", 384),
    ] {
        check(&root.join(name), n, width).map_err(|e| format!("{name}: {e}"))?;
        println!(
            "width={width} rows={n} prefix={} packed_mask_and_append=exact",
            n / width * width
        );
    }
    Ok(())
}
