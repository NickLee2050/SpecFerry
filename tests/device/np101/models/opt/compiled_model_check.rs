//! C64 full-model diagnostic with public SDK ports and a separate KV commit graph.
#[path = "../../../../support/np101/mod.rs"]
mod support;

use serde_json::json;
use specferry_inference::{
  artifacts::write_json,
  generation::GenerationPolicy,
  main_entry,
  sdk_timing::SdkScope,
  session::{generate, Executor},
};
use specferry_np101::{
  api::*,
  opt::{self, GraphRequest, Manifest},
};
use std::{
  fs,
  path::Path,
  process::ExitCode,
  time::{Instant, SystemTime, UNIX_EPOCH},
};

struct Probe {
  commit: GraphBuilder,
  model: GraphBuilder,
  inputs: Vec<Tensor>,
  outputs: Vec<Tensor>,
  position: usize,
  runs: usize,
}

impl Executor for Probe {
  fn reset(&mut self) -> Result<()> {
    for tensor in &self.inputs[4..] {
      upload_tensor(&self.model.graph, tensor.id, &vec![0; tensor.spec.bytes()?])?;
    }
    self.position = 0;
    Ok(())
  }

  fn consume(&mut self, id: u32) -> Result<()> {
    if id >= 50272 || self.position >= 64 {
      return Err("Token or position out of range".into());
    }
    let index = self.position as u32;
    let indices: Vec<_> = (0..16)
      .flat_map(|i| [i, index])
      .flat_map(u32::to_le_bytes)
      .collect();
    let mut mask = [-1e9f32; 64];
    mask[..=self.position].fill(0.);
    for (offset, bytes) in [
      id.to_le_bytes().to_vec(),
      index.to_le_bytes().to_vec(),
      indices,
      encode_floats(&mask, DataType::Float32)?,
    ]
    .iter()
    .enumerate()
    {
      upload_tensor(&self.model.graph, self.inputs[offset].id, bytes)?;
    }
    for (graph, name) in [(&self.model, "full-model"), (&self.commit, "kv-commit")] {
      let _role = SdkScope::new("role", name);
      if !graph.graph.is_verified() {
        return Err(format!("Unverified OPT {name} graph").into());
      }
      graph.run()?;
      self.runs += 1;
    }
    self.position += 1;
    Ok(())
  }

  fn predict(&mut self) -> Result<u32> {
    let token = read_tensor(
      &self.model.graph,
      self.outputs[1].id,
      TensorReadback::SdkCopy,
    )?;
    Ok(u32::from_le_bytes(
      token.try_into().map_err(|_| "Expected one INT32 token")?,
    ))
  }
}

fn run(deployment: &Path, fixture: &Path, output: &Path) -> Result<()> {
  let request = GraphRequest::open(fixture)?;
  let [prompt] = request.requests.as_slice() else {
    return Err("Expected one input".into());
  };
  let expected = &request.expected[0];
  let options = &request.options;
  if !options.model_check(request.config, &request.requests) || expected.len() != 16 {
    return Err("OPT full-model check requires the C64 17/16 device-copy fixture".into());
  }
  let weights = WeightStore::new(deployment)?;
  if weights.pack_id() != options.pack_id {
    return Err("OPT fixture pack ID differs".into());
  }
  opt::validate_model_weights(&weights, request.config, 24)?;
  let root = options
    .package_dir(fixture)?
    .ok_or("Missing OPT package path")?;
  let manifest = Manifest::open(&root)?;
  let inventory = weights
    .records()
    .iter()
    .map(|r| (r.name.clone(), r.bytes))
    .collect();
  manifest.validate(&root, &request.config, weights.pack_id(), &inventory)?;
  manifest.resolve(options)?;
  verify_compiled_sdk(&manifest.sdk)?;
  let entry = manifest
    .graph("fullgraph", None)
    .ok_or("Missing fullgraph")?;
  let spec = CompiledGraphSpec::from_entry(entry, &root, &weights)?;
  let phase = |name: &str| {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_micros() as u64;
    write_json(
      &output.join("phase.json"),
      &json!({"schema_version":2,"phase":name,"unix_us":now}),
    )
  };
  let start = Instant::now();
  phase("Context")?;
  let context = Context::new(MemoryBudget::default())?;
  let model = GraphBuilder::new(&context, 104, 1, None)?;
  let raw = spec
    .inputs
    .iter()
    .map(|&p| model.tensor(p))
    .collect::<Result<Vec<_>>>()?;
  let ports = model.compiled(&spec, &raw, &[])?;
  phase("full-model.SetupVerify")?;
  model.compile(&raw, &ports)?;
  let inputs: Vec<_> = entry.input_order.iter().map(|&i| raw[i]).collect();
  let outputs: Vec<_> = entry.output_order.iter().map(|&i| ports[i]).collect();
  let commit = GraphBuilder::new(&context, 96, 48, None)?;
  let mut sources = Vec::new();
  let mut destinations = Vec::new();
  for (&dest, &source) in inputs[4..].iter().zip(&outputs[2..]) {
    let dst = commit.share(&model, dest)?;
    let src = commit.share(&model, source)?;
    commit.copy(src, dst)?;
    sources.push(src);
    destinations.push(dst);
  }
  phase("kv-commit.SetupVerify")?;
  commit.compile(&sources, &destinations)?;
  let mut probe = Probe {
    commit,
    model,
    inputs,
    outputs,
    position: 0,
    runs: 0,
  };
  let elapsed = start.elapsed().as_secs_f64();
  let before = tensor_transfers();
  let eos = [request.config.eos];
  let policy = GenerationPolicy::new(50272, &eos, 64)?;
  for name in ["warmup", "measured"] {
    phase(name)?;
    let _scope = SdkScope::new("request", name);
    let result = generate(policy, &mut probe, prompt, 16, None)?;
    write_json(&output.join(format!("{name}.json")), &result)?;
    if result["tokens"] != json!(expected) {
      return Err("OPT generated tokens differ".into());
    }
  }
  phase("final.MappedHost")?;
  for (index, name) in [
    (0, "logits"),
    (48, "layer23.present_key"),
    (49, "layer23.present_value"),
  ] {
    let data = read_tensor(
      &probe.model.graph,
      probe.outputs[index].id,
      TensorReadback::MappedHost,
    )?;
    fs::write(output.join(format!("{name}.bin")), data)?;
  }
  phase("release")?;
  let after = tensor_transfers();
  let runs = probe.runs;
  drop(probe);
  let memory = context.memory().clone();
  if memory.live(true) != 0 || memory.live(false) != 0 {
    return Err("OPT payload leaked".into());
  }
  context.close()?;
  write_json(
    &output.join("execution.json"),
    &json!({
      "schema_version":2,"status":"executed","phase":"complete","released":true,
      "pack_id":weights.pack_id(),"uploads":after.uploads-before.uploads,
      "upload_bytes":after.upload_bytes-before.upload_bytes,"reads":after.reads-before.reads,
      "read_bytes":after.read_bytes-before.read_bytes,
      "initialize_seconds":elapsed,"graph_runs":runs,"const_peak_bytes":memory.peak(true),
      "nonconst_peak_bytes":memory.peak(false),"const_live_bytes":memory.live(true),
      "nonconst_live_bytes":memory.live(false),
    }),
  )?;
  phase("complete")
}

fn main() -> ExitCode {
  let usage = "usage: np101_compiled_model_check DEPLOYMENT REQUEST OUTPUT";
  main_entry(usage, |args| {
    let [dir, fixture, out] = args else {
      return Err(usage.into());
    };
    let output = Path::new(out);
    support::run_test(output, || run(Path::new(dir), Path::new(fixture), output))
  })
}
