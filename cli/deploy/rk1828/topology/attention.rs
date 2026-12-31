//! Transform the pinned Qwen IO and rotary expressions without decoding weight data.
use super::*;
use specferry_inference::text::QWEN35_ROTARY_WIDTH;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub(super) enum Action {
  CurrentRows { rows: usize },
  SplitRotary,
}

impl Graph {
  // Return just the positions of the axes, never a modified input model on failure.
  pub(super) fn context_axes(self, capacity: usize) -> Result<Self> {
    if !matches!(capacity, 128 | 512 | 1024 | 2048) {
      return Err("Unsupported Qwen3.5 context capacity".into());
    }
    let mut axes = Graph::default();
    for (kind, src, dst) in [
      ("past", self.inputs, &mut axes.inputs),
      ("present", self.outputs, &mut axes.outputs),
    ] {
      let mut expected = BTreeMap::new();
      for layer in 0..QWEN35_08B.layers {
        let spec = Family::QwenSmall.layer(layer)?;
        if spec.heads == 0 {
          continue;
        }
        let shape = [spec.heads, capacity, spec.width];
        for field in ["key", "value"] {
          expected.insert(format!("L{layer}_{kind}_{field}"), (shape, 1));
        }
      }
      if kind == "past" {
        expected.insert("mask".into(), ([1, 1, capacity], 2));
        expected.insert("slot".into(), ([1, capacity, 1], 1));
      }
      for (index, port) in src.iter().enumerate() {
        let name = port[0].as_str().ok_or("missing decoder port name")?;
        if !matches!(name, "mask" | "slot") && !name.ends_with("_key") && !name.ends_with("_value")
        {
          continue;
        }
        let (dims, axis) = expected
          .remove(name)
          .ok_or_else(|| format!("Unexpected or duplicate context port {name}"))?;
        if port[1] != HALF || port[2] != json!(dims) {
          return Err(format!("Expected {name} to be FP16 {dims:?}").into());
        }
        dst.push(json!([index, axis]));
      }
      if !expected.is_empty() {
        return Err(format!("Missing {kind} context ports {:?}", expected.keys()).into());
      }
    }
    Ok(axes)
  }

  pub(super) fn attention(mut self, action: Action) -> Result<Self> {
    if !self.constants.is_empty() {
      return Err("attention rewrite does not accept tensor payloads".into());
    }
    for (i, node) in self.nodes.iter_mut().enumerate() {
      node.origin = Some(i);
    }
    match action {
      Action::CurrentRows { rows } => self.current_rows(rows)?,
      Action::SplitRotary => self.split_rotary()?,
    }
    Ok(self)
  }

  fn current_rows(&mut self, rows: usize) -> Result<()> {
    for name in ["present_k", "present_v"] {
      let past = name.replace("present_", "past_");
      let full = format!("{name}_full");
      let mut ports = self.outputs.iter_mut().filter(|p| p[0] == name);
      let port = ports.next().ok_or("missing KV append output")?;
      let dims = port[2].as_array_mut().ok_or("invalid KV output shape")?;
      if rows == 0 || dims.len() != 4 || ports.next().is_some() {
        return Err("ambiguous KV append output".into());
      }
      dims[2] = json!(rows);
      let mut nodes = self
        .nodes
        .iter()
        .filter(|n| n.outputs.iter().any(|o| o == name));
      let concat = nodes.next().ok_or("missing KV append operation")?;
      if nodes.next().is_some()
        || concat.op != "Concat"
        || concat.attrs["axis"] != 2
        || concat.inputs.len() != 2
        || concat.inputs[0] != past
        || self.nodes.iter().any(|n| n.outputs.contains(&full))
      {
        return Err(format!("Unexpected KV append operation for {name}").into());
      }
      let current = concat.inputs[1].clone();
      for n in &mut self.nodes {
        for field in n.inputs.iter_mut().chain(&mut n.outputs) {
          if *field == current {
            *field = name.into();
          } else if field == name {
            field.clone_from(&full);
          }
        }
      }
    }
    Ok(())
  }

  // Keep Q/K sharing the same angle split. Retain untouched protobuf nodes verbatim.
  fn split_rotary(&mut self) -> Result<()> {
    let original = std::mem::take(&mut self.nodes);
    let mut producers = HashMap::new();
    for n in &original {
      for output in &n.outputs {
        if !output.is_empty() && producers.insert(output.as_str(), n).is_some() {
          return Err("ambiguous rotary graph producer".into());
        }
      }
    }
    let get = |s: &String| producers.get(s.as_str()).copied();
    let mut angles = None;
    let mut removed = HashSet::new();
    let mut replacements = HashMap::new();
    for add in &original {
      if add.op != "Add" {
        continue;
      }
      let [a, b] = add.inputs.as_slice() else {
        continue;
      };
      let (Some(direct), Some(rotated)) = (get(a), get(b)) else {
        continue;
      };
      if direct.op != "Mul" || rotated.op != "Mul" {
        continue;
      }
      let ([x, cos], [cross, sin]) = (direct.inputs.as_slice(), rotated.inputs.as_slice()) else {
        continue;
      };
      let Some(concat) = get(cross).filter(|n| n.op == "Concat") else {
        continue;
      };
      let [neg, left] = concat.inputs.as_slice() else {
        continue;
      };
      let Some(negative) = get(neg).filter(|n| n.op == "Neg") else {
        continue;
      };
      let [right] = negative.inputs.as_slice() else {
        return Err("invalid Neg".into());
      };
      for side in [left, right] {
        if !get(side).is_some_and(|n| n.op == "Slice" && n.inputs.first() == Some(x)) {
          return Err("Expected two halves of the same rotary input".into());
        }
      }
      let prefix = format!("rotary_{}", replacements.len());
      let mut steps = Graph::default();
      let mut emit = |op: &str, inputs: &[&str], outputs: &[&str], attrs: Value| {
        let name = format!("{prefix}_{}", steps.nodes.len());
        steps.emit(op, inputs, outputs, &name, attrs)
      };
      let coeff = [cos, sin];
      if let Some(prev) = angles {
        if prev != coeff {
          return Err("Q and K rotary tables must agree".into());
        }
      } else {
        angles = Some(coeff);
        for (tag, port) in ["cos", "sin"].into_iter().zip(coeff) {
          if get(port).and_then(|n| n.inputs.first()).map(String::as_str) != Some(tag) {
            return Err("Unknown rotary table inputs".into());
          }
          emit(
            "Split",
            &[port, "rope_half_widths"],
            &[&format!("{tag}_lower"), &format!("{tag}_upper")],
            json!({"axis":3}),
          );
        }
      }
      let out = |key: &str| format!("{prefix}_{key}");
      emit("Mul", &[left, "cos_lower"], &[&out("ac")], json!({}));
      emit("Mul", &[right, "sin_lower"], &[&out("bs")], json!({}));
      emit(
        "Sub",
        &[&out("ac"), &out("bs")],
        &[&out("lower")],
        json!({}),
      );
      emit("Mul", &[right, "cos_upper"], &[&out("bc")], json!({}));
      emit("Mul", &[left, "sin_upper"], &[&out("as")], json!({}));
      emit(
        "Add",
        &[&out("bc"), &out("as")],
        &[&out("upper")],
        json!({}),
      );
      let [result] = add.outputs.as_slice() else {
        return Err("invalid rotary output".into());
      };
      emit(
        "Concat",
        &[&out("lower"), &out("upper")],
        &[result],
        json!({"axis":3}),
      );
      replacements.insert(add.origin, steps.nodes);
      removed.extend([
        direct.origin,
        rotated.origin,
        negative.origin,
        concat.origin,
      ]);
    }
    if replacements.len() != 2 {
      return Err("Expected both Q and K rotary operations".into());
    }
    self.constant("rope_half_widths", "i8", [QWEN35_ROTARY_WIDTH / 2; 2]);
    for n in original {
      if let Some(nodes) = replacements.remove(&n.origin) {
        self.nodes.extend(nodes);
      } else if !removed.contains(&n.origin) {
        self.nodes.push(n);
      }
    }
    Ok(())
  }
}

#[test]
fn reject_cache_append_on_the_head_axis() {
  let mut graph = Graph::default();
  graph.output("present_k", FLOAT, &[1, 2, 512, 8]);
  graph.node(
    "Concat",
    &["past_k", "projected_k"],
    "present_k",
    json!({"axis":1}),
  );
  let error = graph.current_rows(4).unwrap_err();
  assert!(error.to_string().contains("KV append"));
}

#[test]
fn only_cache_and_mask_axes_change() -> Result<()> {
  let full = || {
    let mut graph = Graph::default();
    graph.input("mask", HALF, &[1, 1, 512]);
    graph.input("slot", HALF, &[1, 512, 1]);
    graph.input("hidden", HALF, &[128, 128]);
    for i in (3..24).step_by(4) {
      for name in ["key", "value"] {
        graph.input(&format!("L{i}_past_{name}"), HALF, &[2, 512, 256]);
        graph.output(&format!("L{i}_present_{name}"), HALF, &[2, 512, 256]);
      }
    }
    graph
  };
  let axes = full().context_axes(512)?;
  assert_eq!(axes.inputs.len() + axes.outputs.len(), 26);
  assert!(axes.inputs.iter().all(|p| p[0] != 2));
  let mut missing = full();
  missing.inputs.pop();
  assert!(missing.context_axes(512).is_err());
  let mut wrong = full();
  wrong.outputs[0][1] = json!(FLOAT);
  assert!(wrong.context_axes(512).is_err());
  Ok(())
}

#[test]
fn current_kv_outputs_keep_full_history_for_internal_consumers() -> Result<()> {
  for rows in [1, 4] {
    let mut graph = Graph::default();
    for kind in ["k", "v"] {
      let projected = format!("projected_{kind}");
      let name = format!("present_{kind}");
      graph.op("Identity", &[&format!("current_{kind}")], &projected);
      graph.node(
        "Concat",
        &[&format!("past_{kind}"), &projected],
        &name,
        json!({"axis":2}),
      );
      graph.op("Identity", &[&name], &format!("internal_{kind}"));
      graph.output(&name, FLOAT, &[1, 2, 512, 8]);
    }
    let edited = graph.attention(Action::CurrentRows { rows })?;
    for (i, kind) in ["k", "v"].into_iter().enumerate() {
      let name = format!("present_{kind}");
      assert_eq!(edited.nodes[i * 3].outputs[0], name);
      assert_eq!(
        edited.nodes[i * 3 + 1].inputs,
        [format!("past_{kind}"), name.clone()]
      );
      assert_eq!(edited.nodes[i * 3 + 2].inputs[0], format!("{name}_full"));
      assert_eq!(edited.outputs[i][2][2], rows);
    }
  }
  Ok(())
}
