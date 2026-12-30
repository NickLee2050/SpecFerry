//! Fixed Qwen3.5-0.8B projection, embedding and convolution history on RK1828.
use super::*;
use std::collections::BTreeMap;

const WIDTH: usize = 1024;
const VOCABULARY: usize = 248320;
const SELECTOR: &str = "history_shift_weights";

impl Graph {
  pub(super) fn embedding(&mut self) {
    self.input("token", INT32, &[1]);
    self.output("hidden", HALF, &[1, WIDTH]);
    self.emit(
      "Gather",
      &["table", "token"],
      &["hidden"],
      "embedding",
      json!({"axis":0}),
    );
  }

  pub(super) fn vocabulary(mut self) -> Result<Self> {
    if self.inputs.len() != 2
      || !self.inputs.contains(&json!(["hidden", HALF, [1, WIDTH]]))
      || !self
        .inputs
        .contains(&json!(["weight", HALF, [7760, WIDTH]]))
    {
      return Err("Unexpected streamed head inputs".into());
    }
    let [.., transpose, projection] = self.nodes.as_slice() else {
      return Err("Missing streamed head projection".into());
    };
    if transpose.op != "Transpose"
      || transpose.outputs != ["col"]
      || transpose.inputs.len() != 1
      || projection.op != "MatMul"
      || projection.inputs != ["weight", "col"]
      || projection.outputs != ["logits"]
    {
      return Err("Expected the validated streamed Qwen projection".into());
    }
    let normalized = transpose.inputs[0].clone();
    self.nodes.truncate(self.nodes.len() - 2);
    for (i, node) in self.nodes.iter_mut().enumerate() {
      node.origin = Some(i);
    }
    self.inputs.retain(|p| p[0] != "weight");
    self.outputs.clear();
    self.node(
      "Gemm",
      &[&normalized, "weight"],
      "logits",
      json!({"transB":1}),
    );
    self.node(
      "ArgMax",
      &["logits"],
      "id64",
      json!({"axis":1,"keepdims":1}),
    );
    self.cast("id64", "id", INT32);
    self.output("logits", HALF, &[1, VOCABULARY]);
    self.output("id", INT32, &[1, 1]);
    Ok(self)
  }

  pub(super) fn history(mut self, selectors: &BTreeMap<String, Value>) -> Result<Self> {
    let mut hidden = self.inputs.iter().filter(|p| p[0] == "hidden");
    let Some(rows @ (1 | 8)) = hidden.next().and_then(|p| p[2][0].as_u64()) else {
      return Err("Expected an M1 or M8 DeltaNet graph".into());
    };
    if hidden.next().is_some()
      || !self
        .inputs
        .contains(&json!(["past_recurrent", FLOAT, [16, 128, 128]]))
      || !self
        .inputs
        .contains(&json!(["past_convolution", HALF, [6144, 4]]))
    {
      return Err("Expected Qwen FP32 recurrent state and four FP16 history columns".into());
    }
    let mut count = 0;
    for (i, node) in self.nodes.iter_mut().enumerate() {
      if node.name.rsplit('.').next() != Some("retained_history") {
        node.origin = Some(i);
        continue;
      }
      if node.op != "Slice"
        || node.inputs.len() != 5
        || node.inputs[1..]
          .iter()
          .zip([1, 4, 1, 1])
          .any(|(k, v)| selectors.get(k) != Some(&json!([v])))
      {
        return Err("Unexpected convolution history slice".into());
      }
      count += 1;
      // Toolkit 1.2.0 cycles between Slice and Gather on this fixed window.
      node.op = "MatMul".into();
      node.name = if rows == 1 {
        "history_columns".into()
      } else {
        format!("{}_columns", node.name)
      };
      node.origin = None;
      node.inputs.truncate(1);
      node.inputs.push(SELECTOR.into());
      node.attrs = json!({});
    }
    if count != rows || selectors.contains_key(SELECTOR) {
      return Err("Expected one unmodified history slice per row".into());
    }
    self.constant(SELECTOR, "f2", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    Ok(self)
  }
}
