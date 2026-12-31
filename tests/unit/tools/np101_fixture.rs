//! Synthetic NP101 SoC publication for local inventory and admission tests.
use super::{identity, save, PROGRAM, SUPERVISOR};
use serde_json::{json, Value};
use specferry_inference::{
  text::np101::{Options, MODEL_ID, REVISION},
  Result,
};
use std::{collections::BTreeMap, fs, os::unix::fs::PermissionsExt, path::Path};

pub(super) const MODEL: &str = "22222222222222222222222222222222";
pub(super) const PACK: &str = "11111111111111111111111111111111";

pub(super) fn fixture(dir: &Path, model: &str, id: u8) -> Result<Value> {
  fs::create_dir(dir)?;
  for folder in ["weights", "bin", "request", "model", "runtime"] {
    fs::create_dir(dir.join(folder))?;
  }
  let mut elf = [0u8; 20];
  elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
  elf[16..].copy_from_slice(&[3, 0, 243, 0]);
  for path in [PROGRAM, SUPERVISOR] {
    fs::write(dir.join(path), elf)?;
    fs::set_permissions(dir.join(path), fs::Permissions::from_mode(0o755))?;
  }
  fs::write(dir.join("weights/weights.bin"), [0u8; 2])?;
  let index = format!("specferry-np101-weights 2 {PACK}\na F16 1 0 2\n");
  fs::write(dir.join("weights/weights.index"), &index)?;
  save(
    &dir.join("weights/deployment-manifest.json"),
    &json!({"format":"specferry-np101-weights-v2",
    "pack_id":PACK,"status":"complete","repo_id":MODEL_ID,"revision":REVISION,
    "files":{"weights.index":{"bytes":index.len()},"weights.bin":{"bytes":2}}}),
  )?;
  fs::write(dir.join("model/model-id.txt"), format!("{model}\n"))?;
  fs::write(dir.join("model/layer.nb"), [2, 3, 4])?;
  let layers = "delta delta delta attention\n".repeat(6);
  let config = "1024 3584 8 2 256 128 64 10000000 1e-6 16 128 128 4";
  fs::write(
    dir.join("request/components.txt"),
    format!("specferry-qwen-components 1\n{config}\n{layers}"),
  )?;
  fs::write(dir.join("request/policy.txt"), "248320 128 0 248044 16 1")?;
  fs::write(dir.join("request/tokens.txt"), "1 7 9")?;
  let options = json!({"schema_version":2,"pack_id":PACK});
  save(&dir.join("request/run-options.json"), &options)?;
  save(
    &dir.join("request/request.json"),
    &json!({"schema_version":2,"pack_id":PACK,"repo_id":MODEL_ID,
      "revision":REVISION,"target":"soc","options":Options::default(),
      "tokens":[1,7,9],"capacity":128,"maximum":16,"repeats":1,
      "selection":{"mode":"greedy","effective":{"bos_token_id":null,"eos_token_id":248044,
        "pad_token_id":null,"do_sample":false,"max_new_tokens":16}}}),
  )?;
  save(
    &dir.join("request/reference.json"),
    &json!({"pack_id":PACK}),
  )?;
  for name in ["hidden", "recurrent", "keys", "values"] {
    fs::write(dir.join(format!("request/expected.{name}.bin")), [0u8; 2])?;
  }
  let sdk = identity::LIBRARIES
    .into_iter()
    .map(|n| (n, 1))
    .collect::<BTreeMap<_, _>>();
  let doc = json!({
    "schema_version":2,"target":identity::SOC_PROFILE,"pack_id":PACK,
    "model_id":model,"bundle_id":format!("{id:032x}"),"model_family":"qwen3_5",
    "supervisor_implementation":"rust-process-v2",
    "request_options":options,"linux_memory_reserve_mib":64,
    "driver_parameters":{"contiguousBase":0x68000000,"contiguousSize":0x88000000u64,"stuckDump":1},
    "sdk":{"profile":identity::SOC_PROFILE,"libraries":sdk},
  });
  refresh(dir, doc)
}

pub(super) fn refresh(dir: &Path, mut doc: Value) -> Result<Value> {
  let mut files = json!({});
  let mut total = 0;
  for folder in ["weights", "bin", "request", "model"] {
    for file in fs::read_dir(dir.join(folder))? {
      let file = file?;
      let size = file.metadata()?.len();
      let name = format!("{folder}/{}", file.file_name().to_string_lossy());
      files[name] = json!({"bytes":size,"executable":folder == "bin"});
      total += size;
    }
  }
  doc["files"] = files;
  doc["payload_bytes"] = json!(total);
  save(&dir.join("bundle.json"), &doc)?;
  Ok(doc)
}
