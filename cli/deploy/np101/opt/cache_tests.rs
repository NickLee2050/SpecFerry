//! Exercise the actual cache subgraph and the runtime's source/destination slot rule.
use super::*;
use crate::deploy::np101::opt::cpu::half;
use onnx_protobuf::GraphProto;
use specferry_inference::opt_plan::kv_transfer_slots;
use std::collections::BTreeMap;

const CAP: usize = 4;
const WIDTH: usize = 64;
const HEADS: usize = 16;

fn program(update: KvUpdate, cache: Dtype) -> Result<GraphProto> {
  let root = tempfile::tempdir()?;
  std::fs::write(root.path().join("weights.bin"), [])?;
  let mut g = Graph::new(root.path(), &serde_json::json!({"tensors":[]}))?;
  let spec = GraphSpec {
    role: "fullgraph".into(),
    layer: None,
    capacity: CAP,
    cache,
    update,
  };
  let dtype = if cache == Dtype::F32 { F32 } else { F16 };
  g.input("kv_indices", I64, &[HEADS, 2]);
  spec.selection(&mut g);
  for part in ["key", "value"] {
    g.input(&format!("past_{part}"), dtype, &[HEADS, CAP, WIDTH]);
    let input = g.input(&format!("projection_{part}"), F16, &[1, HEADS * WIDTH]);
    let attention = spec.update_cache(&mut g, "", part, &input);
    let (mode, count) = if update == KvUpdate::NarrowSelect {
      ("current", 1)
    } else {
      ("present", CAP)
    };
    g.output(&format!("{mode}_{part}"), dtype, &[HEADS, count, WIDTH]);
    g.output(&attention, F16, &[HEADS, CAP, WIDTH]);
  }
  Ok(g.finish("cache")?.graph.unwrap())
}

type Values = BTreeMap<String, Vec<f32>>;

fn run(graph: &GraphProto, mut env: Values) -> Values {
  for init in &graph.initializer {
    assert_eq!(init.data_type, I64);
    let values = init
      .raw_data
      .chunks_exact(8)
      .map(|x| i64::from_le_bytes(x.try_into().unwrap()) as f32)
      .collect();
    env.insert(init.name.clone(), values);
  }
  for node in &graph.node {
    let arg = |i: usize| &env[&node.input[i]];
    let data = match node.op_type.as_str() {
      "Unsqueeze" | "Identity" | "Reshape" => arg(0).clone(),
      "Slice" => {
        assert_eq!(
          (&arg(1)[..], &arg(2)[..], &arg(3)[..]),
          (&[1.][..], &[2.][..], &[1.][..])
        );
        arg(0).chunks_exact(2).map(|pair| pair[1]).collect()
      }
      "Equal" => arg(0)
        .iter()
        .flat_map(|a| arg(1).iter().map(move |b| u8::from(a == b) as f32))
        .collect(),
      "Cast" if node.attribute[0].i == i64::from(F16) => arg(0).iter().copied().map(half).collect(),
      "Cast" => arg(0).clone(),
      "Where" => arg(2)
        .iter()
        .enumerate()
        .map(|(i, &v)| {
          let row = i / WIDTH;
          if arg(0)[row] != 0. {
            arg(1)[row / CAP * WIDTH + i % WIDTH]
          } else {
            v
          }
        })
        .collect(),
      "ScatterND" => {
        let mut prior = arg(0).clone();
        for (index, value) in arg(1).chunks_exact(2).zip(arg(2).chunks_exact(WIDTH)) {
          let begin = (index[0] as usize * CAP + index[1] as usize) * WIDTH;
          prior[begin..begin + WIDTH].copy_from_slice(value);
        }
        prior
      }
      op => panic!("Unexpected cache operator {op}"),
    };
    env.insert(node.output[0].clone(), data);
  }
  env
}

#[test]
fn selected_cache_matches_scatter_for_overwrites_edges_and_signed_zero() -> Result<()> {
  let values = [
    0.,
    -0.,
    2f32.powi(-24),
    -2f32.powi(-24),
    2f32.powi(-126),
    1.0000001,
  ];
  let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
  let mut feed = Values::new();
  for (i, part) in ["key", "value"].iter().enumerate() {
    feed.insert(
      format!("past_{part}"),
      (0..HEADS * CAP * WIDTH)
        .map(|j| values[(i + j) % values.len()])
        .collect(),
    );
  }
  let scatter = program(KvUpdate::Scatter, Dtype::F32)?;
  let select = program(KvUpdate::Select, Dtype::F32)?;
  let narrow = program(KvUpdate::NarrowSelect, Dtype::F32)?;
  let fp16 = program(KvUpdate::NarrowSelect, Dtype::F16)?;
  for (step, position) in [0, CAP - 1, 1, 0].into_iter().enumerate() {
    let indices = (0..HEADS)
      .flat_map(|h| [h as f32, position as f32])
      .collect();
    feed.insert("kv_indices".into(), indices);
    for (i, part) in ["key", "value"].iter().enumerate() {
      feed.insert(
        format!("projection_{part}"),
        (0..HEADS * WIDTH)
          .map(|j| half(values[(j + i + step) % values.len()]))
          .collect(),
      );
    }
    let expected = run(&scatter, feed.clone());
    let mut half_feed = feed.clone();
    for part in ["key", "value"] {
      for value in half_feed.get_mut(&format!("past_{part}")).unwrap() {
        *value = half(*value);
      }
    }
    let outputs = [
      run(&select, feed.clone()),
      run(&narrow, feed.clone()),
      run(&fp16, half_feed.clone()),
    ];
    for part in ["key", "value"] {
      let past = format!("past_{part}");
      let attention = format!("attention_{part}");
      let present = format!("present_{part}");
      for (i, output) in outputs.iter().enumerate() {
        assert_eq!(bits(&output[&attention]), bits(&expected[&attention]));
        let short = i != 0;
        let key = if short {
          format!("current_{part}")
        } else {
          present.clone()
        };
        let (src, dst) = kv_transfer_slots(short, position, CAP)?;
        let mut state = if i == 2 {
          half_feed[&past].clone()
        } else {
          feed[&past].clone()
        };
        for head in 0..HEADS {
          let from = (head * (if short { 1 } else { CAP }) + src) * WIDTH;
          let to = (head * CAP + dst) * WIDTH;
          state[to..to + WIDTH].copy_from_slice(&output[&key][from..from + WIDTH]);
        }
        let target = if i == 2 {
          &expected[&attention]
        } else {
          &expected[&present]
        };
        assert_eq!(bits(&state), bits(target));
        if !short {
          assert_eq!(bits(&output[&key]), bits(target));
        }
      }
      feed.insert(past, expected[&present].clone());
    }
  }
  assert!(kv_transfer_slots(true, CAP, CAP).is_err());
  Ok(())
}
