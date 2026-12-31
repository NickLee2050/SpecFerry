//! Run the vendor converter without access to galcore. Read back its actual ABI.
use onnx_protobuf::ModelProto;
use regex::Regex;
use serde_json::json;
use serde_yaml_ng::Value;
use specferry_inference::{
  artifacts::{write_json, Dtype, Port},
  Result,
};
use std::{
  collections::BTreeMap,
  fs,
  path::Path,
  process::{Command, Stdio},
};

pub const BINARY: &str = "export_model_nbg_unify/network_binary.nb";
pub fn length(path: &Path) -> Result<usize> {
  let meta = path.symlink_metadata()?;
  if !meta.is_file() || meta.len() == 0 {
    return Err(format!("Expected a nonempty regular file: {}", path.display()).into());
  }
  Ok(meta.len().try_into()?)
}

/// Each Pegasus process owns two BLAS threads. Leave space for its compiler IR,
/// graph tensors and the OS. Cap the pool when a cgroup limits host memory.
pub fn jobs(requested: Option<usize>) -> Result<rayon::ThreadPool> {
  let logical = std::thread::available_parallelism()?.get();
  let mem = fs::read_to_string("/proc/meminfo")?;
  let mut free = mem
    .lines()
    .find_map(|l| l.strip_prefix("MemAvailable:"))
    .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
    .ok_or("Cannot determine available host memory")?
    .saturating_mul(1024);
  let memory = |name: &str| {
    fs::read_to_string(format!("/sys/fs/cgroup/memory.{name}"))
      .ok()?
      .trim()
      .parse::<u64>()
      .ok()
  };
  if let (Some(limit), Some(used)) = (memory("max"), memory("current")) {
    free = free.min(limit.saturating_sub(used));
  }
  let max = ((logical / 2).max(1)).min((free.saturating_sub(2 << 30) / (3 << 30)) as usize);
  if max == 0 || requested == Some(0) {
    return Err("Insufficient converter worker budget".into());
  }
  Ok(
    rayon::ThreadPoolBuilder::new()
      .num_threads(requested.unwrap_or(max).min(max))
      .build()?,
  )
}

const PEGASUS: &str = "/root/Quantize_toolkit/quantize-toolkit-binary/bin/pegasus";
const SIMULATOR: &str = "/usr/local/VeriSilicon/VivanteIDE5.6.0/cmdtools/vsimulator";

fn invoke(rootfs: &Path, directory: &Path, label: &str, arguments: &[&str]) -> Result<()> {
  if !label
    .bytes()
    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    || arguments.is_empty()
  {
    return Err("Invalid converter stage".into());
  }
  let log = fs::File::create(directory.join(format!("{label}.log")))?;
  let mut cmd = Command::new("timeout");
  // Clear the host environment before launching bubblewrap. Version 0.4
  // supports --setenv but lacks --clearenv.
  cmd
    .env_clear()
    .env("PATH", "/usr/bin:/bin")
    .args([
      "--kill-after=10",
      "1800",
      "bwrap",
      "--unshare-user",
      "--unshare-pid",
      "--unshare-ipc",
      "--unshare-uts",
      "--die-with-parent",
      "--ro-bind",
    ])
    .arg(rootfs.canonicalize()?)
    .args([
      "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--bind",
    ])
    .arg(directory.canonicalize()?)
    .args([
      "/work",
      "--chdir",
      "/work",
      "--setenv",
      "HOME",
      "/tmp",
      "--setenv",
      "PATH",
      "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
      "--setenv",
      "PYTHONDONTWRITEBYTECODE",
      "1",
      "--setenv",
      "TF_CPP_MIN_LOG_LEVEL",
      "2",
      "--setenv",
      "OMP_NUM_THREADS",
      "2",
      "--setenv",
      "OPENBLAS_NUM_THREADS",
      "2",
      "--",
      PEGASUS,
    ])
    .args(arguments)
    .stdin(Stdio::null())
    .stderr(log.try_clone()?)
    .stdout(log);
  let command: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy()).collect();
  write_json(
    &directory.join(format!("{label}.json")),
    &json!({"command":command}),
  )?;
  let status = cmd.status()?;
  if !status.success() {
    return Err(format!("Converter {label} failed ({status}), see {label}.log").into());
  }
  Ok(())
}

pub fn compile_model(rootfs: &Path, dir: &Path) -> Result<()> {
  let run = |label: &str, args: &[&str]| invoke(rootfs, dir, label, args);
  run(
    "import",
    &[
      "import",
      "onnx",
      "--model",
      "model.onnx",
      "--output-model",
      "model.json",
      "--output-data",
      "model.data",
    ],
  )?;
  run(
    "inputmeta",
    &[
      "generate",
      "inputmeta",
      "--model",
      "model.json",
      "--separated-database",
      "--input-meta-output",
      "inputmeta.yml",
    ],
  )?;
  run(
    "postprocess",
    &[
      "generate",
      "postprocess-file",
      "--model",
      "model.json",
      "--postprocess-file-output",
      "postprocess.yml",
    ],
  )?;
  // Pegasus assumes image input by default. Preserve the tensor layout and dtype.
  let input = dir.join("inputmeta.yml");
  let mut meta: Value = serde_yaml_ng::from_reader(fs::File::open(&input)?)?;
  for db in meta["input_meta"]["databases"]
    .as_sequence_mut()
    .ok_or("Missing databases")?
  {
    for port in db["ports"].as_sequence_mut().ok_or("Missing ports")? {
      let params = &port["preprocess"]["preproc_node_params"];
      if params["add_preproc_node"].as_bool() != Some(false)
        || params["preproc_type"].as_str() != Some("TENSOR")
      {
        return Err("Unexpected image preprocessing".into());
      }
      port["category"] = "undefined".into();
      port["preprocess"]["reverse_channel"] = false.into();
    }
  }
  fs::write(input, serde_yaml_ng::to_string(&meta)?)?;
  let output = dir.join("postprocess.yml");
  let mut post: Value = serde_yaml_ng::from_reader(fs::File::open(&output)?)?;
  for port in post["postprocess"]["app_postprocs"]
    .as_sequence_mut()
    .ok_or("Missing postprocess")?
  {
    port["postproc_params"]["force_float32"] = false.into();
  }
  fs::write(output, serde_yaml_ng::to_string(&post)?)?;
  run(
    "export",
    &[
      "export",
      "ovxlib",
      "--model",
      "model.json",
      "--model-data",
      "model.data",
      "--dtype",
      "float32",
      "--target-ide-project",
      "linux64",
      "--with-input-meta",
      "inputmeta.yml",
      "--output-path",
      "export_model/network",
      "--pack-nbg-unify",
      "--postprocess-file",
      "postprocess.yml",
      "--optimize",
      "VIP9000LD_PLUS_PID0X1000001D",
      "--viv-sdk",
      SIMULATOR,
    ],
  )
}

pub fn version(directory: &Path) -> Result<[u32; 3]> {
  let header = fs::read_to_string(directory.join("export_model/vnn_network.h"))?;
  let mut values = [0; 3];
  for (index, part) in ["MAJOR", "MINOR", "PATCH"].iter().enumerate() {
    let pattern = Regex::new(&format!(r"#define\s+VNN_VERSION_{part}\s+\(?([0-9]+)"))?;
    values[index] = pattern.captures(&header).ok_or("Missing VNN version")?[1].parse()?;
  }
  Ok(values)
}

fn bindings(text: &str, direction: &str) -> Result<(Vec<usize>, Vec<usize>)> {
  if !matches!(direction, "input" | "output") {
    return Err("Invalid port direction".into());
  }
  let assignments = |target: &str| -> Result<Vec<(usize, usize)>> {
    let pattern = format!(r"{target}->{direction}\.tensors\[(\d+)\]\s*=\s*norm_tensor\[(\d+)\]");
    Regex::new(&pattern)?
      .captures_iter(text)
      .map(|c| Ok((c[1].parse()?, c[2].parse()?)))
      .collect()
  };
  let mut public = assignments("graph")?;
  public.sort_unstable();
  let mut node = assignments(r"node\[0\]")?;
  node.truncate(public.len());
  if public.is_empty()
    || public.len() != node.len()
    || [public.as_slice(), node.as_slice()]
      .iter()
      .any(|v| v.iter().enumerate().any(|(i, p)| p.0 != i))
  {
    return Err("Invalid or incomplete vendor port indices".into());
  }
  let slots: Vec<_> = node.iter().map(|p| p.1).collect();
  let order = public
    .iter()
    .map(|&(_, id)| {
      slots
        .iter()
        .position(|&tensor| tensor == id)
        .ok_or("Unbound public tensor")
    })
    .collect::<std::result::Result<Vec<_>, _>>()?;
  let mut sorted = order.clone();
  sorted.sort_unstable();
  if !sorted.iter().copied().eq(0..order.len()) {
    return Err("Invalid port permutation".into());
  }
  Ok((slots, order))
}

// The exporter may decorate e.g. "hidden_out". A short matching prefix
// ("hidden") must not override that longer source port.
fn resolve_name<'a>(name: &str, names: impl Iterator<Item = &'a str>) -> Result<&'a str> {
  let mut candidates = names
    .filter(|p| {
      name == *p || name.starts_with(&format!("{p}_")) || name.contains(&format!("_{p}/out0"))
    })
    .collect::<Vec<_>>();
  candidates.sort_by_key(|p| std::cmp::Reverse((*p == name, p.len())));
  match candidates.as_slice() {
    [] => Err(format!("Unknown vendor tensor {name}").into()),
    [a, b, ..] if a.len() == b.len() => Err(format!("Ambiguous vendor tensor {name}").into()),
    [best, ..] => Ok(best),
  }
}

/// Node descriptors and the mapping from public graph ports to their node slots.
pub struct PortBindings {
  pub ports: Vec<Port>,
  pub order: Vec<usize>,
}

pub fn compiled_ports(dir: &Path, model: &ModelProto) -> Result<(PortBindings, PortBindings)> {
  let text = fs::read_to_string(dir.join("export_model_nbg_unify/vnn_network.c"))?;
  let graph = model.graph.as_ref().ok_or("Missing source graph")?;
  let pattern = Regex::new(concat!(
    r"(?s)/\*\s*@([^*]+):out0\s*\*/(.*?",
    r"NEW_NORM_TENSOR\(norm_tensor\[(\d+)\],\s*attr,\s*VSI_NN_TYPE_(\w+)\))"
  ))?;
  let rank = Regex::new(r"attr.dim_num\s*=\s*(\d+)")?;
  let size = Regex::new(r"attr.size\[(\d+)\]\s*=\s*(\d+)")?;
  let mut definitions = BTreeMap::new();
  for captures in pattern.captures_iter(&text) {
    let name = captures[1].trim();
    let name = resolve_name(
      name,
      graph
        .input
        .iter()
        .chain(&graph.output)
        .map(|p| p.name.as_str()),
    )?;
    let dims: usize = rank.captures(&captures[2]).ok_or("No port rank")?[1].parse()?;
    let mut shape = Vec::new();
    for c in size.captures_iter(&captures[2]).take(dims) {
      if c[1].parse::<usize>()? != shape.len() {
        return Err("Unexpected SDK dimension order".into());
      }
      shape.push(c[2].parse()?);
    }
    if dims == 0 || shape.len() != dims || shape.contains(&0) {
      return Err("Incomplete port shape".into());
    }
    let dtype = match &captures[4] {
      "FLOAT16" => Dtype::F16,
      "FLOAT32" => Dtype::F32,
      "INT32" => Dtype::I32,
      other => return Err(format!("Unknown wrapper type {other}").into()),
    };
    let port = Port {
      name: name.into(),
      dtype,
      shape,
    };
    if definitions
      .insert(captures[3].parse::<usize>()?, port)
      .is_some()
    {
      return Err("Duplicate tensor definition".into());
    }
  }
  let resolve = |direction: &str, expected: usize| -> Result<PortBindings> {
    let (slots, order) = bindings(&text, direction)?;
    if slots.len() != expected {
      return Err("Generated port count differs".into());
    }
    let ports = slots
      .iter()
      .map(|slot| {
        definitions
          .get(slot)
          .cloned()
          .ok_or("Missing tensor definition")
      })
      .collect::<std::result::Result<_, _>>()?;
    Ok(PortBindings { ports, order })
  };
  Ok((
    resolve("input", graph.input.len())?,
    resolve("output", graph.output.len())?,
  ))
}

#[test]
fn port_order_uses_identity_even_when_shapes_match() -> Result<()> {
  assert_eq!(
    resolve_name("hidden_out", ["hidden", "hidden_out"].into_iter())?,
    "hidden_out"
  );
  let temp = tempfile::tempdir()?;
  let path = temp.path().join("export_model_nbg_unify");
  fs::create_dir(&path)?;
  let wrapper = path.join("vnn_network.c");
  let mut model = ModelProto::new();
  let graph = model.graph.mut_or_insert_default();
  let port = |name: &str| onnx_protobuf::ValueInfoProto {
    name: name.into(),
    ..Default::default()
  };
  graph.input.push(port("input"));
  graph.output.extend([port("hidden"), port("hidden_out")]);
  let mut text = String::new();
  for (slot, name) in [(2, "input"), (3, "hidden_out_0"), (4, "hidden")] {
    text.push_str(&format!(
      "/* @{name}:out0 */ attr.dim_num = 1; attr.size[0] = 16;
       NEW_NORM_TENSOR(norm_tensor[{slot}], attr, VSI_NN_TYPE_FLOAT16);\n"
    ));
  }
  text.push_str(
    "node[0]->input.tensors[0] = norm_tensor[2];
    graph->input.tensors[0] = norm_tensor[2];
    node[0]->output.tensors[0] = norm_tensor[3];
    node[0]->output.tensors[1] = norm_tensor[4];
    graph->output.tensors[1] = norm_tensor[3];
    graph->output.tensors[0] = norm_tensor[4];",
  );
  fs::write(&wrapper, &text)?;
  let (inputs, outputs) = compiled_ports(temp.path(), &model)?;
  assert_eq!(inputs.order, [0]);
  assert_eq!(outputs.order, [1, 0]);
  assert_eq!(outputs.ports[0].name, "hidden_out");
  assert_eq!(outputs.ports[1].name, "hidden");
  assert!(bindings(&text.replace("[4]", "[3]"), "output").is_err());
  for bad in [
    text.replace("hidden_out_0", "unknown"),
    text.replace("[4]", "[3]"),
    text.replace("attr.size[0]", "attr.size[1]"),
  ] {
    fs::write(&wrapper, bad)?;
    assert!(compiled_ports(temp.path(), &model).is_err());
  }
  Ok(())
}
