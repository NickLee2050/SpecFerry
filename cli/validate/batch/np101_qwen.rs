//! Offline checks of sealed generation snapshots. Ordered generation and reset
//! checks still belong to the platform validator.
use super::{Dtype, Pair, Prefixes, Result};
use serde::{
  de::{self, DeserializeOwned},
  Deserialize, Deserializer,
};
use serde_json::Value;
use std::{collections::BTreeMap, io::BufReader, path::Path};

#[derive(Deserialize)]
struct Request {
  capacity: u64,
  repeats: u64,
}

#[derive(Deserialize)]
struct Reference {
  consumed: u64,
  #[serde(deserialize_with = "ordered_snapshots")]
  snapshots: Vec<(String, Spec)>,
}

// Sealed reports follow declaration order. Deserializing to a JSON map would sort the keys.
fn ordered_snapshots<'de, D: Deserializer<'de>>(
  input: D,
) -> std::result::Result<Vec<(String, Spec)>, D::Error> {
  struct Entries;

  impl<'de> de::Visitor<'de> for Entries {
    type Value = Vec<(String, Spec)>;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
      f.write_str("hidden, recurrent, keys and values snapshot contracts")
    }

    fn visit_map<M: de::MapAccess<'de>>(
      self,
      mut map: M,
    ) -> std::result::Result<Self::Value, M::Error> {
      let mut items = Vec::with_capacity(4);
      while let Some((name, spec)) = map.next_entry::<String, Spec>()? {
        if !matches!(name.as_str(), "hidden" | "recurrent" | "keys" | "values")
          || items.iter().any(|(key, _)| key == &name)
        {
          return Err(de::Error::custom(format!(
            "Unexpected or duplicate snapshot: {name}"
          )));
        }
        items.push((name, spec));
      }
      if items.len() != 4 {
        return Err(de::Error::invalid_length(items.len(), &self));
      }
      Ok(items)
    }
  }

  input.deserialize_map(Entries)
}

#[derive(Deserialize, PartialEq)]
struct Spec {
  shape: Vec<u64>,
  dtype: String,
  // Compare the entire K/V declaration, including any additional metadata.
  #[serde(flatten)]
  extra: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct Tolerance {
  atol: f64,
  rtol: f64,
}

#[derive(Deserialize)]
struct Tolerances {
  fp16_pipeline: Tolerance,
  fp32_state_from_fp16_pipeline: Tolerance,
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
  let (file, _) = super::super::open_tensor(path)?;
  serde_json::from_reader(BufReader::new(file))
    .map_err(|e| format!("{}: {e}", path.display()).into())
}

fn check_file(path: &Path, size: u64) -> Result<()> {
  if !path
    .metadata()
    .is_ok_and(|m| m.is_file() && m.len() == size)
  {
    return Err(format!("Missing or wrong-size snapshot: {}", path.display()).into());
  }
  Ok(())
}

fn product(shape: &[u64]) -> Result<u64> {
  shape
    .iter()
    .try_fold(1u64, |n, &d| n.checked_mul(d))
    .ok_or_else(|| "Snapshot size overflow".into())
}

pub(super) fn pairs(fixture: &Path, device: &Path) -> Result<Vec<Pair>> {
  let Request { capacity, repeats } = read(&fixture.join("request.json"))?;
  let Reference {
    consumed,
    snapshots,
  } = read(&fixture.join("reference.json"))?;
  if consumed == 0 || consumed > capacity || !(1..=3).contains(&repeats) {
    return Err("Invalid Qwen request extent".into());
  }
  let spec = |name: &str| {
    snapshots
      .iter()
      .find(|(key, _)| key == name)
      .map(|(_, s)| s)
  };
  if spec("keys") != spec("values") {
    return Err("Expected matching K/V contracts".into());
  }
  let tolerances: Tolerances = serde_json::from_str(include_str!(
    "../../../tools/validate/qwen3_5/tolerances.json"
  ))?;
  let mut pairs = Vec::with_capacity(4 * repeats as usize);
  for (name, spec) in snapshots {
    let dtype = match spec.dtype.as_str() {
      "<f2" => Dtype::F16,
      "<f4" => Dtype::F32,
      _ => return Err(format!("Invalid snapshot dtype: {name}").into()),
    };
    if spec.shape.is_empty() || spec.shape.contains(&0) {
      return Err(format!("Invalid snapshot shape: {name}").into());
    }
    let width = dtype.width() as u64;
    let elements = product(&spec.shape)?;
    let size = product(&[elements, width])?;
    let reference = fixture.join(format!("expected.{name}.bin"));
    check_file(&reference, size)?;
    let mut prefixes = None;
    if matches!(name.as_str(), "keys" | "values") {
      if spec.shape.len() != 4 || spec.shape[2] != consumed {
        return Err("K/V shape differs from the consumed extent".into());
      }
      if consumed != capacity {
        // The device stores all capacity slots per head. The reference packs visible slots.
        prefixes = Some(Prefixes {
          visible: product(&[consumed, spec.shape[3], width])?,
          stride: product(&[capacity, spec.shape[3], width])?,
        });
      }
    }
    let physical = prefixes.map_or(Ok(size), |p| p.file_len(size))?;
    let tolerance = if name == "recurrent" {
      &tolerances.fp32_state_from_fp16_pipeline
    } else {
      &tolerances.fp16_pipeline
    };
    for index in 0..repeats {
      let actual = device.join(format!("measured.{index}.{name}.bin"));
      check_file(&actual, physical)?;
      pairs.push(Pair {
        id: format!("request.{index}.{name}"),
        reference: reference.clone(),
        actual,
        prefixes,
        dtype: Some(dtype),
        elements: Some(elements),
        row_elements: None,
        atol: Some(tolerance.atol),
        rtol: Some(tolerance.rtol),
        bitwise: false,
        snapshots: false,
      });
    }
  }
  Ok(pairs)
}

#[cfg(test)]
mod tests;
