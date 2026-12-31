//! Explicit NP101 device probe.
#[path = "../../../support/np101/mod.rs"]
mod support;

use specferry_inference::main_entry;
use specferry_np101::api::*;
use std::path::Path;
use std::process::ExitCode;
use TensorReadback::SdkCopy;

const USAGE: &str = "usage: np101_kv_cache_check OUTPUT [HEADS HEAD_DIM CAPACITY]";

fn check(bytes: Vec<u8>, expected: &[f32], label: &str) -> Result<()> {
  let packed = encode_floats(expected, DataType::Float16)?;
  if bytes != packed {
    let first = bytes
      .iter()
      .zip(&packed)
      .take_while(|(a, b)| a == b)
      .count();
    return Err(format!("{label} mismatch at byte {first}").into());
  }
  Ok(())
}

fn exercise(ctx: &Context, kv: KvSpec) -> Result<usize> {
  let producer = Graph::new(ctx, 2, 0)?;
  let zeros = vec![0; kv.slot().bytes()?];
  let key = add_tensor(&producer, kv.slot(), false, &zeros)?;
  let value = add_tensor(&producer, kv.slot(), false, &zeros)?;
  let cache = KvCache::new(ctx, &producer, key, value, kv, KvWriteMode::CopyGraph)?;
  let reader = GraphBuilder::new(ctx, 3, 1, None)?;
  for wrong in [
    TensorSpec::new(DataType::Float16, [kv.head_dim * kv.heads, 1]),
    TensorSpec::new(DataType::Float32, kv.slot().shape),
  ] {
    if bind_tensor(&producer.binding(key), &reader.graph, wrong).is_ok() {
      return Err("binding accepted an incompatible shape or dtype".into());
    }
  }
  let keys = Tensor {
    id: cache.retain_keys(&reader.graph)?,
    spec: kv.tensor(),
  };
  let values = Tensor {
    id: cache.retain_values(&reader.graph)?,
    spec: kv.tensor(),
  };
  let sum = reader.binary(Op::Add, keys, values)?;
  reader.compile(&[keys, values], &[sum])?;
  let elements = kv.tensor().elements()?;
  let mut expected = [0; 3].map(|_| vec![0.0; elements]);
  let c = kv.capacity;
  let positions = [0, 1 % c, 3 % c, 7 % c, c / 2, c - 1, 1 % c, 0];
  for pass in 0..2 {
    for (iteration, pos) in positions.into_iter().enumerate() {
      println!("write pass={pass} position={pos}");
      let mut next = [0; 2].map(|_| Vec::with_capacity(kv.head_dim * kv.heads));
      for head in 0..kv.heads {
        for dim in 0..kv.head_dim {
          let k = 0.125 * (1 + pass + iteration) as f32 + 0.25 * head as f32;
          let v = 0.5 + 0.5 * head as f32 + 0.0625 * (dim % 4) as f32;
          next[0].push(k);
          next[1].push(v);
          let offset = (head * c + pos) * kv.head_dim + dim;
          for (plane, data) in expected.iter_mut().zip([k, v, k + v]) {
            plane[offset] = data;
          }
        }
      }
      for (id, data) in [key, value].into_iter().zip(next) {
        upload_tensor(&producer, id, &encode_floats(&data, DataType::Float16)?)?;
      }
      cache.write(pos)?;
      reader.run()?;
      if pass == 0 || iteration + 1 == positions.len() {
        // The reader must see committed data before either parent has been mapped.
        check(
          read_tensor(&reader.graph, sum.id, SdkCopy)?,
          &expected[2],
          "fixed reader",
        )?;
        check(cache.read_keys(SdkCopy)?, &expected[0], "key storage")?;
        check(cache.read_values(SdkCopy)?, &expected[1], "value storage")?;
      }
    }
  }
  if cache.write(c).is_ok() || cache.writes() != 16 {
    return Err("invalid slot was not rejected before submission".into());
  }
  Ok(cache.revalidations())
}

fn run(args: &[std::ffi::OsString]) -> Result<()> {
  let spec = match args {
    [_] => KvSpec {
      heads: 2,
      head_dim: 256,
      capacity: 512,
    },
    [_, heads, dim, size] => KvSpec {
      heads: support::integer(heads)?,
      head_dim: support::integer(dim)?,
      capacity: support::integer(size)?,
    },
    _ => return Err(USAGE.into()),
  };
  spec.validate()?;
  if spec
    .token_bytes()?
    .checked_mul(spec.capacity)
    .is_none_or(|n| n > SEGMENT_PAYLOAD_LIMIT)
  {
    return Err("KV storage exceeds application segment".into());
  }
  let output = Path::new(&args[0]);
  support::run_test(output, || {
    let rechecks = support::with_context(|ctx| exercise(ctx, spec))?;
    let bytes = spec.token_bytes()?;
    specferry_inference::artifacts::write_json(
      &output.join("cache.json"),
      &serde_json::json!({
        "status":"numerical_pass", "writes":16,
        "cache_payload_bytes": bytes * spec.capacity, "write_payload_bytes": bytes,
        "copy_graph_revalidations":rechecks, "fixed_reader_verifications":1, "released":true,
        "hardware_execution_proven":false, "device_residency_verified":false,
      }),
    )
  })
}

fn main() -> ExitCode {
  main_entry(USAGE, run)
}
