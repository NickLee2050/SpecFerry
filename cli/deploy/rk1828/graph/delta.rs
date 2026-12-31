//! Validate DeltaNet source layers and record graph identities after export.
use super::*;
use crate::deploy::graphs::GRAPH_FILES;
use std::{fs::File, io::Write};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Record {
  Pair {
    layer: usize,
    inputs: Vec<String>,
    outputs: Vec<String>,
  },
  Prefill {
    stage: Stage,
  },
}

pub(super) fn pair(source: &Path, layer: usize) -> Result<[PathBuf; 2]> {
  // Only workers after attention can be paired. The initial layers require embedding.
  if layer == 0 || layer >= LAYERS || layer % ATTENTION_INTERVAL != 0 {
    return Err(format!("Layer {layer} does not start a paired DeltaNet worker").into());
  }
  let graph = |n, file: &str| -> Result<PathBuf> {
    let dir = source.join(format!("layer-{n:02}"));
    let report: Value = serde_json::from_reader(File::open(dir.join("compiled.json"))?)?;
    if report["layer"] != n || report["verified_checkpoint"] != true {
      return Err(format!("Missing verified DeltaNet conversion for layer {n}").into());
    }
    Ok(dir.join(file))
  };
  Ok([graph(layer, "post.onnx")?, graph(layer + 1, "pre.onnx")?])
}

pub(super) fn record(source: &Path, output: &Path, record: Record) -> Result<Value> {
  let (name, data) = match record {
    Record::Pair {
      layer,
      inputs,
      outputs,
    } => {
      let mut lengths = BTreeMap::new();
      for path in pair(source, layer)? {
        lengths.insert(
          path.strip_prefix(source)?.to_owned(),
          path.metadata()?.len(),
        );
      }
      (
        "manifest.json",
        json!({
          "layers":[layer,layer+1],"rows":1,"inputs":inputs,"outputs":outputs,
          "source_bytes":lengths,"onnx_bytes":output.join("model.onnx").metadata()?.len()
        }),
      )
    }
    Record::Prefill { stage } => {
      let stages: &[&str] = match stage {
        Stage::Pre => &["pre", "gate"],
        Stage::Post => &["post"],
      };
      let mut artifacts = BTreeMap::new();
      for stage in stages {
        for file in GRAPH_FILES {
          let name = format!("{stage}/{file}");
          artifacts.insert(name.clone(), output.join(name).metadata()?.len());
        }
      }
      (
        "provenance.json",
        json!({"source_bytes":source.metadata()?.len(),"artifacts":artifacts}),
      )
    }
  };
  writeln!(File::create_new(output.join(name))?, "{data:#}")?;
  Ok(Value::Null)
}

#[test]
fn reject_invalid_delta_pair_before_export() -> Result<()> {
  use std::fs;
  let root = std::env::temp_dir().join(format!("specferry-delta-pair-{}", std::process::id()));
  fs::create_dir(&root)?;
  let check = |layer: usize| super::run(json!({"action":"delta-pair","source":root,"layer":layer}));
  for layer in [0, 1, 2, 3, 39, 40] {
    assert!(check(layer).unwrap_err().to_string().contains("paired"));
  }
  let checkpoint = |n: usize, layer: usize, verified: bool| -> Result<()> {
    let dir = root.join(format!("layer-{n:02}"));
    fs::create_dir_all(&dir)?;
    let status = json!({"layer":layer, "verified_checkpoint":verified});
    fs::write(dir.join("compiled.json"), status.to_string())?;
    Ok(())
  };
  checkpoint(4, 4, true)?;
  for (layer, verified) in [(5, false), (6, true)] {
    checkpoint(5, layer, verified)?;
    assert!(check(4).unwrap_err().to_string().contains("layer 5"));
  }
  assert_eq!(fs::read_dir(&root)?.count(), 2);
  fs::remove_dir_all(root)?;
  Ok(())
}
