//! Converter-specific checks for the generated primitive and sealed OPT programs.
use super::graph::GraphSpec;
use crate::deploy::np101::compiled::{self, length, BINARY, SIMULATOR};
use onnx_protobuf::ModelProto;
use regex::Regex;
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{check_ports, read_json, write_json},
  opt_plan::{source_weights, Entry},
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  io::{BufWriter, Write},
  path::Path,
};

const PRIMITIVE: &str = "export_model/vnn_network.c";

fn argmax(text: &str) -> Result<(String, String, bool)> {
  let matcher = Regex::new(r"NEW_VXNODE\(node\[(\d+)\], VSI_NN_OP_ARGMAX[^;]+;")?;
  let ids: Vec<_> = matcher
    .captures_iter(text)
    .map(|c| c[1].to_owned())
    .collect();
  let [id] = ids.as_slice() else {
    return Err("OPT requires exactly one generated ArgMax".into());
  };
  let tensor = format!("node[{id}]->output.tensors[0]");
  let pattern = format!(
    r"NEW_(?:VIRTUAL|NORM)_TENSOR\({}, attr, VSI_NN_TYPE_(INT16|INT32)\)",
    regex::escape(&tensor)
  );
  let matcher = Regex::new(&pattern)?;
  let mut matches = matcher.captures_iter(text);
  let first = matches.next().ok_or("Unknown ArgMax intermediate")?;
  if matches.next().is_some() {
    return Err("Duplicate ArgMax declaration".into());
  }
  let mut result = text.to_owned();
  let narrow = &first[1] == "INT16";
  if narrow {
    result.replace_range(first.get(1).unwrap().range(), "INT32");
  }
  Ok((result, tensor, narrow))
}

fn simulator(root: &Path, dir: &Path, label: &str, arguments: Vec<String>) -> Result<()> {
  let mut command = vec![
    "env".into(),
    "-C".into(),
    "/work/export_model".into(),
    format!("VIVANTE_SDK_DIR={SIMULATOR}"),
    format!("VSIMULATOR_CONFIG={SIMULATOR}/../common/cfg/VIP9000LD_PLUS_PID0X1000001D.config"),
    format!("LD_LIBRARY_PATH={SIMULATOR}/lib:{SIMULATOR}/lib/x64_linux:{SIMULATOR}/../common/lib"),
    "VIV_VX_ENABLE_SAVE_NETWORK_BINARY=1".into(),
    "VIV_VX_SAVE_NETWORK_BINARY_PATH=/work/repaired-run.nb".into(),
    "VIV_VX_PROFILE=0".into(),
  ];
  command.extend(arguments);
  let args = command.iter().map(String::as_str).collect::<Vec<_>>();
  compiled::invoke(root, dir, label, &args)
}

fn rebuild_selection(root: &Path, dir: &Path, spec: &GraphSpec) -> Result<()> {
  let primitive = dir.join(PRIMITIVE);
  let (source, tensor, narrow) = argmax(&fs::read_to_string(&primitive)?)?;
  fs::write(&primitive, source)?;
  // The original Pegasus rootfs only ships GCC 9. Run the compiler inside
  // that same read-only rootfs to keep its ABI and simulator libraries paired.
  let compiler =
    if root.join("usr/bin/clang").try_exists()? || root.join("usr/local/bin/clang").try_exists()? {
      "clang"
    } else if root.join("usr/bin/gcc-9").try_exists()? {
      "gcc-9"
    } else {
      return Err("No Clang or pinned Pegasus GCC 9 inside the vendor rootfs".into());
    };
  let mut build = [compiler, "-O2", "-DLINUX", "-D__linux__", "-I."]
    .map(String::from)
    .to_vec();
  for suffix in ["", "VX", "CL", "ovxlib", "jpeg"] {
    build.push(format!("-I{SIMULATOR}/include/{suffix}"));
  }
  build.extend(
    [
      "main.c",
      "vnn_network.c",
      "vnn_pre_process.c",
      "vnn_post_process.c",
    ]
    .map(String::from),
  );
  for suffix in ["lib", "lib/x64_linux", "../common/lib"] {
    build.push(format!("-L{SIMULATOR}/{suffix}"));
  }
  for lib in [
    "OpenVX", "OpenVXU", "CLC", "VSC", "GAL", "ovxlib", "Emulator", "vdtproxy", "jpeg", "m",
  ] {
    build.push(format!("-l{lib}"));
  }
  build.extend(["-o", "compile_binary"].map(String::from));
  simulator(root, dir, "selection-build", build)?;
  // The simulator must execute preprocessing and one complete run. Saving only
  // after Verify produced networks rejected by the v105 importer.
  let mut args = vec!["./compile_binary".into(), "network.export.data".into()];
  for input in spec.ports()?.0 {
    let path = format!("{}.tensor", input.name);
    let mut writer = BufWriter::new(fs::File::create_new(dir.join("export_model").join(&path))?);
    for i in 0..input.shape.iter().product::<usize>() {
      let value = match input.name.as_str() {
        "token" => 2,
        "kv_indices" if i % 2 == 0 => (i / 2) as i32,
        "attention_mask" if i != 0 => -1_000_000_000,
        _ => 0,
      };
      writeln!(writer, "{value}")?;
    }
    writer.flush()?;
    args.push(path);
  }
  simulator(root, dir, "selection-rebuild", args)?;
  let repaired = dir.join("repaired-run.nb");
  let bytes = length(&repaired)?;
  length(&dir.join(BINARY))?;
  if fs::copy(repaired, dir.join(BINARY))? != bytes as u64 {
    return Err("Truncated OPT simulator binary".into());
  }
  write_json(
    &dir.join("selection-repair.json"),
    &json!({
      "tensor":tensor,"intermediate":"INT32","changed":narrow,
      "header_unchanged":true,"simulator_run":true,"bytes":bytes
    }),
  )
}

fn check_ffn_precision(text: &str) -> Result<()> {
  let comments = Regex::new(r"^\s*@?([^\s:]+):(out0|data)\s*$")?;
  let declarations = Regex::new(r"NEW_(?:VIRTUAL|NORM|CONST)_TENSOR\([^;]*VSI_NN_TYPE_(\w+)")?;
  let mut tensors = Vec::new();
  for section in text.split("/*").skip(1) {
    let Some((comment, body)) = section.split_once("*/") else {
      continue;
    };
    if let (Some(name), Some(dtype)) = (comments.captures(comment), declarations.captures(body)) {
      tensors.push((name[1].to_owned(), dtype[1].to_owned()));
    }
  }
  let require = |marker: &str, expected: &str| -> Result<()> {
    let mut selected = tensors
      .iter()
      .filter(|(name, _)| name.contains(marker))
      .peekable();
    if selected.peek().is_none() || selected.any(|(_, dtype)| dtype != expected) {
      return Err(format!("Expected {expected} for generated OPT FFN tensor {marker}").into());
    }
    Ok(())
  };
  for marker in [
    "_fp32",
    "_mean",
    "_centered",
    "_variance",
    "_sqrt",
    "_inverse",
    "_normalized",
    "_affine",
  ] {
    require(marker, "FLOAT32")?;
  }
  for marker in [
    "fc1_0_product",
    "fc2_0_product",
    "residual0",
    "norm0_output",
  ] {
    require(marker, "FLOAT16")?;
  }
  Ok(())
}

fn check_ffn(dir: &Path, spec: &GraphSpec) -> Result<()> {
  let single = spec.role == "ffn-finish";
  if single {
    check_ffn_precision(&fs::read_to_string(dir.join(PRIMITIVE))?)?;
  }
  let meta = read_json(&dir.join("export_model_nbg_unify/nbg_meta.json"))?;
  let m = if single { 1 } else { 16 };
  for key in ["Inputs", "Outputs"] {
    let ports = meta[key].as_object().ok_or("Missing sealed FFN ports")?;
    if ports.len() != 1
      || ports
        .values()
        .any(|p| p["shape"] != json!([m, 1024]) || (!single && p["dtype"] != "float16"))
    {
      return Err("Invalid sealed OPT FFN dimensions or precision".into());
    }
  }
  Ok(())
}

pub fn compile(root: &Path, dir: &Path, spec: &GraphSpec) -> Result<()> {
  let precision = match spec.role.as_str() {
    "qkv" | "out" | "head" | "prefill-ffn" => "float",
    _ => "float32",
  };
  compiled::compile_model(root, dir, precision)?;
  if spec.role == "fullgraph" {
    rebuild_selection(root, dir, spec)?;
  }
  Ok(())
}

pub fn audit(
  dir: &Path,
  spec: &GraphSpec,
  model: &ModelProto,
  source: &Value,
  weights: &BTreeMap<String, usize>,
) -> Result<Entry> {
  let bytes = length(&dir.join(BINARY))?;
  let full = spec.role == "fullgraph";
  if full {
    let (_, tensor, narrow) = argmax(&fs::read_to_string(dir.join(PRIMITIVE))?)?;
    let repair = read_json(&dir.join("selection-repair.json"))?;
    if narrow
      || repair["simulator_run"] != true
      || repair["tensor"] != tensor
      || repair["intermediate"] != "INT32"
      || repair["bytes"] != bytes
      || repair["header_unchanged"] != true
    {
      return Err("OPT ArgMax requires a complete INT32 simulator rebuild".into());
    }
  }
  if matches!(spec.role.as_str(), "ffn-finish" | "prefill-ffn") {
    check_ffn(dir, spec)?;
  }
  let (inputs, outputs) = compiled::compiled_ports(dir, model, full)?;
  let (expected_in, expected_out) = spec.ports()?;
  if matches!(
    spec.role.as_str(),
    "ffn-finish" | "prefill-ffn" | "qkv" | "out" | "head"
  ) {
    let probe = &source["probe"];
    if probe["status"] != "passed"
      || probe["rows"] != expected_in[0].shape[1]
      || probe["outputs"] != expected_out.len()
      || !probe["cpu_max_abs_error"]
        .as_f64()
        .is_some_and(|e| (0.0..=0.02).contains(&e))
      || length(&dir.join("input0.bin"))? != 2 * expected_in[0].shape.iter().product::<usize>()
    {
      return Err("Missing OPT CPU precision check or projection input".into());
    }
    for (i, port) in expected_out.iter().enumerate() {
      if length(&dir.join(format!("expected{i}.bin")))? != 2 * port.shape.iter().product::<usize>()
      {
        return Err("OPT probe output length differs from its port".into());
      }
    }
  }
  let order = |direction: &str, n: usize| -> Result<Vec<usize>> {
    if full {
      Ok((0..n).collect())
    } else {
      compiled::public_port_order(dir, direction)
    }
  };
  let input_order = order("input", inputs.len())?;
  let output_order = order("output", outputs.len())?;
  check_ports(&inputs, &input_order, &expected_in, spec.role == "decoder")?;
  check_ports(
    &outputs,
    &output_order,
    &expected_out,
    matches!(spec.role.as_str(), "qkv" | "decoder"),
  )?;
  let sources = source_weights(&spec.role, spec.layer, weights)?;
  if source["sources"] != json!(sources)
    || source["spec"] != json!(spec)
    || source["onnx_bytes"] != length(&dir.join("model.onnx"))?
  {
    return Err(format!("Mismatched OPT export source {}", spec.name()).into());
  }
  let payload = source["constant_bytes"]
    .as_u64()
    .ok_or("Missing OPT constant size")?;
  let constant_bytes = bytes
    .max(length(&dir.join("model.data"))?)
    .max(usize::try_from(payload)?);
  Ok(Entry {
    role: spec.role.clone(),
    layer: spec.layer,
    path: format!("{}/{BINARY}", spec.name()),
    bytes,
    constant_bytes,
    graph_version: compiled::version(dir)?,
    sources,
    inputs,
    outputs,
    input_order,
    output_order,
    metadata: spec.metadata(),
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fix_only_the_unique_argmax_intermediate() -> Result<()> {
    let c = concat!(
      "NEW_VXNODE(node[34], VSI_NN_OP_ARGMAX, 1, 1);\n",
      "NEW_NORM_TENSOR(node[34]->output.tensors[0], attr, VSI_NN_TYPE_INT16);\n",
      "NEW_NORM_TENSOR(node[3]->output.tensors[0], attr, VSI_NN_TYPE_INT16);\n"
    );
    let (fixed, _, changed) = argmax(c)?;
    assert!(changed);
    assert_eq!(fixed.matches("INT16").count(), 1);
    assert!(!argmax(&fixed)?.2);
    assert!(argmax(&format!("{c}{c}")).is_err());
    assert!(argmax(&c.replace("INT16", "UINT16")).is_err());
    Ok(())
  }
}
