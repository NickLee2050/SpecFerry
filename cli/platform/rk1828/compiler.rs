//! Read the RKNN3 data block without rendering or executing the HTML report.
use crate::common::Query;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn model_data(html: &str) -> Query<Value> {
  let (_, data) = html
    .split_once("const modelData = ")
    .ok_or("Missing RKNN3 model data")?;
  // Reports can end at the JSON object, or continue with a JS statement and HTML.
  let mut stream = serde_json::Deserializer::from_str(data).into_iter::<Value>();
  let model = stream
    .next()
    .ok_or("Empty RKNN3 model data")?
    .map_err(|e| e.to_string())?;
  let tail = data[stream.byte_offset()..].trim_start();
  if !tail.is_empty() && !tail.starts_with(';') {
    return Err("Invalid RKNN3 model data terminator".into());
  }
  Ok(model)
}

fn list<'a>(obj: &'a Value, key: &str) -> Query<&'a [Value]> {
  obj[key]
    .as_array()
    .filter(|v| !v.is_empty())
    .map(Vec::as_slice)
    .ok_or_else(|| format!("Missing or empty {key}"))
}

fn size(item: &Value, key: &str) -> Query<u64> {
  item[key].as_u64().ok_or_else(|| format!("Missing {key}"))
}

pub(crate) fn estimate(name: Option<&str>, html: &str, sizes: &[u64]) -> Query<Value> {
  let weights = sizes.iter().try_fold(0u64, |sum, n| {
    sum.checked_add(*n).ok_or("Weight size overflow")
  })?;
  let model = model_data(html)?;
  let mut peaks = BTreeMap::<u64, u64>::new();
  let mut command = 0;
  for sub in list(&model, "sub_models")? {
    for graph in list(sub, "compute_graphs")? {
      for (i, core) in list(graph, "memory_allocations")?.iter().enumerate() {
        let index = core
          .get("core_index")
          .and_then(Value::as_u64)
          .unwrap_or(i as u64);
        let entry = peaks.entry(index).or_default();
        *entry = (*entry).max(size(core, "total_size")?);
      }
      for task in list(graph, "tasks")? {
        let mut total = 0u64;
        for part in list(task, "commands")? {
          total = total
            .checked_add(size(part, "size")?)
            .ok_or("Command overflow")?;
        }
        command = command.max(total);
      }
    }
  }
  let mut io = 0;
  for config in list(&model["header"], "io_configs")? {
    let mut total = 0u64;
    for port in list(config, "inputs")?
      .iter()
      .chain(list(config, "outputs")?)
    {
      total = total
        .checked_add(size(port, "plan_size")?)
        .ok_or("IO overflow")?;
    }
    io = io.max(total);
  }
  let mib = |bytes: u64| bytes as f64 / 1048576.;
  let peak = peaks.values().max().ok_or("No memory allocations")?;
  let shapes = list(&model["header"], "io_configs")?
    .iter()
    .map(|config| {
      let shapes = |kind: &str| {
        config[kind]
          .as_array()
          .into_iter()
          .flatten()
          .map(|port| (&port["name"], &port["shape"]))
          .collect::<Vec<_>>()
      };
      json!({"inputs":shapes("inputs"),"outputs":shapes("outputs")})
    })
    .collect::<Vec<_>>();
  let mut output = json!({
    "job":name,"source":"model_report.html",
    "weights_mib":(weights>0).then(||mib(weights)), "peak_core_mib":mib(*peak),
    "io_mib":mib(io), "max_command_bytes":command, "core_bytes":peaks,
    "weight_file_bytes":sizes, "io_bytes":io,"shapes":shapes,
    "cores":model["header"]["npu_core_number"]
  });
  // The generic estimator also accepts Session, multi-core and split-weight
  // reports. Only offer the graph-loader budget where every input is available.
  if let [weight] = sizes {
    let io = &model["header"]["io_configs"][0];
    let names = |kind: &str| {
      io[kind].as_array().and_then(|ports| {
        ports
          .iter()
          .map(|p| p["name"].as_str())
          .collect::<Option<Vec<_>>>()
      })
    };
    if let (Some(inputs), Some(outputs)) = (names("inputs"), names("outputs")) {
      match binding_cost(&model, *weight, &inputs, &outputs) {
        Ok(bytes) => output["graph_budget_bytes"] = json!(bytes),
        Err(e) => output["graph_budget_unavailable"] = json!(e),
      }
    }
  }
  Ok(output)
}

fn aligned(n: u64) -> Query<u64> {
  n.checked_next_multiple_of(4096)
    .filter(|v| *v > 0)
    .ok_or_else(|| "Invalid port size".into())
}

/// Account for RKNN3's own peak plus separately bound, page-rounded IO. Do not
/// substitute the raw IO or task sizes printed by `analyze compilation`.
fn binding_cost(model: &Value, weight: u64, inputs: &[&str], outputs: &[&str]) -> Query<u64> {
  if !(1..=1 << 30).contains(&weight) {
    return Err("Graph weight size outside the 1 GiB loader range".into());
  }
  let [sub] = list(model, "sub_models")? else {
    return Err("Expected exactly one sub-model".into());
  };
  let graphs = list(sub, "compute_graphs")?;
  let configs = list(&model["header"], "io_configs")?;
  let count = 1;
  if graphs.len() != count
    || configs.len() != count
    || model["header"]
      .get("npu_core_number")
      .is_some_and(|n| n != 1)
  {
    return Err(format!(
      "Expected {count} single-core graph and IO configuration(s)"
    ));
  }
  let mut peak = 0;
  let mut sizes = vec![0; inputs.len() + outputs.len()];
  for (shape, (graph, io)) in graphs.iter().zip(configs).enumerate() {
    let [core] = list(graph, "memory_allocations")? else {
      return Err("Expected a single memory allocation plan".into());
    };
    if core["core_index"] != 0 || core["weights_size"] != weight {
      return Err("Unexpected graph weight plan".into());
    }
    let total = size(core, "total_size")?;
    if total < weight {
      return Err("Weight exceeds planned graph memory".into());
    }
    peak = peak.max(total);
    let ins = list(io, "inputs")?;
    let outs = list(io, "outputs")?;
    if ins.len() != inputs.len()
      || outs.len() != outputs.len()
      || io.get("shape_id").is_some_and(|id| id != shape)
    {
      return Err("Unexpected shape order or port count".into());
    }
    let ports = ins.iter().chain(outs).zip(inputs.iter().chain(outputs));
    for (i, (p, &name)) in ports.enumerate() {
      if p["name"] != name
        || p["type"] != "float16"
        || p.get("plan_core_id").is_some_and(|n| n != 0)
      {
        return Err(format!("Invalid port {i}, expected {name} on core 0"));
      }
      sizes[i] = sizes[i].max(aligned(size(p, "plan_size")?)?);
    }
  }
  let io = sizes
    .into_iter()
    .try_fold(0u64, u64::checked_add)
    .ok_or("IO overflow")?;
  peak
    .checked_add(io)
    .and_then(|n| n.checked_add(io))
    .and_then(|n| n.checked_add(1 << 18))
    .ok_or_else(|| "Graph budget overflow".into())
}

#[cfg(test)]
mod tests {
  use super::*;

  fn kv_report() -> Value {
    let mut ports: Vec<_> = ["hidden", "cos", "sin", "key", "value", "mask"]
      .into_iter()
      .map(|name| json!({"name":name, "plan_size":64,"type":"float16"}))
      .collect();
    for p in &mut ports[3..5] {
      *p = json!({"name":p["name"], "type":"float16", "layout":"NC1HWC2",
        "orig_shape":[1,2,1023,512],"shape":[1,1,1023,512,16],"plan_core_id":0,
        "plan_size":16760832,"stride":[8380416,8380416,8192,16,1]});
    }
    json!({"header":{"io_configs":[{"inputs":ports,"outputs":[
      {"name":"result","type":"float16","plan_size":64}]}]},
      "sub_models":[{"compute_graphs":[{"memory_allocations":[
        {"core_index":0,"weights_size":1,"total_size":552*(1 << 20)}]}]}]})
  }

  fn cost(data: &Value) -> Query<u64> {
    binding_cost(
      data,
      1,
      &["hidden", "cos", "sin", "key", "value", "mask"],
      &["result"],
    )
  }

  #[test]
  fn refuses_an_extra_graph_or_core_weight_mismatch_and_size_overflow() {
    let original = kv_report();
    let reject = |v: &Value| assert!(cost(v).is_err());
    let mut bad = original.clone();
    bad["sub_models"][0]["compute_graphs"]
      .as_array_mut()
      .unwrap()
      .push(json!({}));
    reject(&bad);
    for (key, n) in [
      ("core_index", 1),
      ("weights_size", 2),
      ("total_size", u64::MAX),
    ] {
      let mut bad = original.clone();
      bad["sub_models"][0]["compute_graphs"][0]["memory_allocations"][0][key] = json!(n);
      reject(&bad);
    }
    let mut bad = original;
    bad["header"]["io_configs"][0]["inputs"][0]["plan_size"] = json!(u64::MAX);
    reject(&bad);
  }
}
