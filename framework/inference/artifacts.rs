//! Deployment metadata shared by the host packager and the device runtime.
use crate::Result;
use serde::{
  de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor},
  Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, fmt, fs, io::Write, path::Path};

pub const SCHEMA: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Dtype {
  F16,
  F32,
  I32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Port {
  pub name: String,
  pub dtype: Dtype,
  pub shape: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sdk {
  pub profile: String,
  pub libraries: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry<T> {
  pub role: String,
  pub layer: Option<usize>,
  pub path: String,
  pub bytes: usize,
  pub constant_bytes: usize,
  pub graph_version: [u32; 3],
  pub sources: BTreeMap<String, usize>,
  pub inputs: Vec<Port>,
  pub outputs: Vec<Port>,
  pub input_order: Vec<usize>,
  pub output_order: Vec<usize>,
  pub metadata: T,
}

impl<T> Entry<T> {
  pub fn validate(&self, root: &Path) -> Result<std::path::PathBuf> {
    if !root.symlink_metadata()?.is_dir()
      || self.bytes == 0
      || self.path.contains(['\\', '\0', '\n', '\r'])
      || self.path.split('/').any(|s| matches!(s, "" | "." | ".."))
    {
      return Err("Expected a nonempty graph and a package-relative path".into());
    }
    let mut path = root.to_owned();
    let mut parts = self.path.split('/').peekable();
    while let Some(part) = parts.next() {
      path.push(part);
      let m = path.symlink_metadata()?;
      if if parts.peek().is_some() {
        !m.is_dir()
      } else {
        !m.is_file() || m.len() != self.bytes as u64
      } {
        return Err(format!("Invalid graph file or length: {}", path.display()).into());
      }
    }
    Ok(path)
  }
}

/// The slot map is indexed by semantic position, including same-shaped K/V pairs.
pub fn check_ports(
  actual: &[Port],
  order: &[usize],
  expected: &[Port],
  reorder: bool,
) -> Result<()> {
  if actual.len() != expected.len() || order.len() != expected.len() {
    return Err("Unexpected graph port count".into());
  }
  let mut seen = vec![false; order.len()];
  for (index, &slot) in order.iter().enumerate() {
    if (!reorder && slot != index) || actual.get(slot) != Some(&expected[index]) || seen[slot] {
      return Err(format!("Incorrect binding for {}", expected[index].name).into());
    }
    seen[slot] = true;
  }
  Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest<T> {
  pub schema_version: u32,
  pub pack_id: String,
  pub kind: String,
  pub capacity: usize,
  pub sdk: Sdk,
  pub graphs: Vec<Entry<T>>,
}

impl<T> Manifest<T> {
  pub fn read(path: &Path) -> Result<Self>
  where
    T: DeserializeOwned,
  {
    let manifest: Self = serde_json::from_value(read_json(path)?)?;
    manifest.check_header()?;
    Ok(manifest)
  }

  pub fn write(&self, path: &Path) -> Result<()>
  where
    T: Serialize,
  {
    self.check_header()?;
    let mut file = fs::File::create_new(path)?;
    file.write_all(&serde_json::to_vec_pretty(self)?)?;
    file.sync_all()?;
    Ok(())
  }

  fn check_header(&self) -> Result<()> {
    if self.schema_version != SCHEMA
      || !valid_id(&self.pack_id)
      || self.capacity == 0
      || self.graphs.is_empty()
    {
      return Err(format!("Expected deployment schema {SCHEMA} and a nonempty package").into());
    }
    Ok(())
  }
}

/// Keep readers from observing partial records. Durable publication also syncs the directory.
pub fn atomic_write(path: &Path, bytes: &[u8], durable: bool) -> std::io::Result<()> {
  use std::{
    io,
    os::unix::fs::OpenOptionsExt,
    sync::atomic::{AtomicU64, Ordering},
  };
  static NEXT: AtomicU64 = AtomicU64::new(0);
  let dir = path
    .parent()
    .ok_or(io::Error::other("Missing output directory"))?;
  let dir = if dir.as_os_str().is_empty() {
    Path::new(".")
  } else {
    dir
  };
  let tmp = dir.join(format!(
    ".write-{}-{}",
    std::process::id(),
    NEXT.fetch_add(1, Ordering::Relaxed)
  ));
  let mut file = fs::OpenOptions::new()
    .write(true)
    .create_new(true)
    .mode(0o600)
    .open(&tmp)?;
  let result = (|| {
    file.write_all(bytes)?;
    if durable {
      file.sync_all()?;
    }
    fs::rename(&tmp, path)
  })();
  if result.is_err() {
    let _ = fs::remove_file(&tmp);
  }
  result?;
  if durable {
    fs::File::open(dir)?.sync_all()?;
  }
  Ok(())
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
  let mut data = serde_json::to_vec(value)?;
  data.push(b'\n');
  atomic_write(path, &data, false)?;
  Ok(())
}

/// IDs identify one packing operation. The file and tensor layouts are checked separately.
pub fn valid_id(id: &str) -> bool {
  id.len() == 32
    && id
      .bytes()
      .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

// Reject duplicates even in variable-key objects such as weight and SDK library maps.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
  fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
    struct Fields;
    impl<'de> Visitor<'de> for Fields {
      type Value = Unique;
      fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("JSON with unique object keys")
      }
      fn visit_bool<E>(self, v: bool) -> std::result::Result<Unique, E> {
        Ok(Unique(v.into()))
      }
      fn visit_u64<E>(self, v: u64) -> std::result::Result<Unique, E> {
        Ok(Unique(v.into()))
      }
      fn visit_i64<E>(self, v: i64) -> std::result::Result<Unique, E> {
        Ok(Unique(v.into()))
      }
      fn visit_f64<E>(self, v: f64) -> std::result::Result<Unique, E> {
        Ok(Unique(v.into()))
      }
      fn visit_unit<E>(self) -> std::result::Result<Unique, E> {
        Ok(Unique(Value::Null))
      }
      fn visit_str<E>(self, v: &str) -> std::result::Result<Unique, E> {
        Ok(Unique(v.into()))
      }
      fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> std::result::Result<Unique, S::Error> {
        let mut values = Vec::new();
        while let Some(Unique(value)) = seq.next_element()? {
          values.push(value);
        }
        Ok(Unique(Value::Array(values)))
      }
      fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<Unique, M::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
          if out.contains_key(&key) {
            return Err(de::Error::custom(format!(
              "duplicate configuration key: {key}"
            )));
          }
          out.insert(key, map.next_value::<Unique>()?.0);
        }
        Ok(Unique(Value::Object(out)))
      }
    }
    d.deserialize_any(Fields)
  }
}

pub fn parse_json(bytes: &[u8]) -> Result<Value> {
  Ok(serde_json::from_slice::<Unique>(bytes)?.0)
}

pub fn read_json(path: &Path) -> Result<Value> {
  if !path.symlink_metadata()?.is_file() {
    return Err(format!("Expected regular file {}", path.display()).into());
  }
  parse_json(&fs::read(path)?).map_err(|e| format!("{}: {e}", path.display()).into())
}

#[test]
fn duplicate_metadata_never_overwrites_a_valid_entry() {
  assert!(parse_json(br#"{"payload":[{"id":"1","id":"2"}]}"#).is_err());
  assert_eq!(parse_json(br#"{"bytes":32}"#).unwrap()["bytes"], 32);
}
