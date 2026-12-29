//! Read the RKNN3 data block without rendering or executing the HTML report.
use crate::common::Query;
use serde_json::{json, Value};

pub(crate) fn estimate(name: Option<&str>, html: &str, sizes: &[u64]) -> Query<Value> {
  let weights = sizes.iter().try_fold(0u64, |sum, n| {
    sum.checked_add(*n).ok_or("Weight size overflow")
  })?;
  let data = html
    .split_once("const modelData = ")
    .and_then(|(_, s)| s.split_once(";\n"))
    .ok_or("Missing RKNN3 model data")?
    .0;
  let model: Value = serde_json::from_str(data).map_err(|e| e.to_string())?;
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
  let mut peaks = std::collections::BTreeMap::<u64, u64>::new();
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
  Ok(json!({
    "job":name,"source":"model_report.html",
    "weights_mib":(weights>0).then(||mib(weights)), "peak_core_mib":mib(*peak),
    "io_mib":mib(io), "max_command_bytes":command, "core_bytes":peaks,
    "weight_file_bytes":sizes, "io_bytes":io,"shapes":shapes,
    "cores":model["header"]["npu_core_number"]
  }))
}
