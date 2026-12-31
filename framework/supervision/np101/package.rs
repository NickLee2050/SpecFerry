//! The publication binds model and weight generations, the request, SDK and
//! inventory. Each board receipt additionally binds local filesystem metadata.
use super::{identity, read, save, SDK, SUPERVISOR};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use specferry_inference::{
  artifacts::{valid_id, Sdk},
  text::np101::{Request, MODEL_ID, REVISION},
  Result,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

const MANIFEST: &str = "bundle.json";
const RECEIPT: &str = ".deployment-verified.json";
const SOURCE: &str = ".model-source.json";
const WEIGHTS: &str = "weights/weights.bin";
const INDEX: &str = "weights/weights.index";
const WEIGHT_MANIFEST: &str = "weights/deployment-manifest.json";
const REQUEST: &str = "request/run-options.json";
const MODEL_DIRS: [&str; 2] = ["weights", "model"];
pub const MODEL_FAMILY: &str = "qwen3_5";
pub const PROGRAM: &str = "bin/specferry_qwen_generate";
pub const REQUEST_FILES: [&str; 10] = [
  "request.json",
  "reference.json",
  "run-options.json",
  "components.txt",
  "policy.txt",
  "tokens.txt",
  "expected.hidden.bin",
  "expected.recurrent.bin",
  "expected.keys.bin",
  "expected.values.bin",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
  pub bytes: u64,
  pub executable: bool,
}

#[derive(Debug, Deserialize)]
pub struct Manifest {
  pub bundle_id: String,
  pub model_id: String,
  pub pack_id: String,
  pub model_family: String,
  pub files: BTreeMap<String, Entry>,
  pub payload_bytes: u64,
  pub sdk: Sdk,
  pub request_options: Value,
  pub driver_parameters: BTreeMap<String, u64>,
  pub linux_memory_reserve_mib: u64,
}

pub fn safe_name(s: &str) -> bool {
  !s.is_empty()
    && !matches!(s, "." | "..")
    && !s.starts_with('-')
    && s
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

pub fn safe_relative(name: &str) -> bool {
  !name.contains(['\r', '\n', '\t', '\\', '\0'])
    && !name.split('/').any(|s| matches!(s, "" | "." | ".."))
}

pub fn stamp(path: &Path) -> Result<Value> {
  let m = path.symlink_metadata()?;
  if !m.is_file() {
    return Err(format!("expected regular file: {}", path.display()).into());
  }
  Ok(json!([
    m.dev(),
    m.ino(),
    m.len(),
    m.mtime(),
    m.mtime_nsec(),
    m.ctime(),
    m.ctime_nsec(),
    m.mode()
  ]))
}

fn elf(path: &Path) -> Result<()> {
  let mut header = [0; 20];
  File::open(path)?.read_exact(&mut header)?;
  if &header[..7] != b"\x7fELF\x02\x01\x01"
    || header[18..] != [243, 0]
    || !matches!(u16::from_le_bytes([header[16], header[17]]), 2 | 3)
  {
    return Err(format!("expected RISC-V ELF64 executable: {}", path.display()).into());
  }
  Ok(())
}

impl Manifest {
  pub(super) fn check_model(&self) -> Result<()> {
    if self.model_family != MODEL_FAMILY {
      return Err(format!("unsupported NP101 model family: {}", self.model_family).into());
    }
    Ok(())
  }

  pub fn parse(doc: &Value) -> Result<Self> {
    if doc["schema_version"] != 2
      || doc["target"] != identity::SOC_PROFILE
      || doc["supervisor_implementation"] != "rust-process-v2"
      || doc.get("verified_prefill_cache").is_some()
    {
      return Err("unsupported SoC package or supervisor".into());
    }
    let m: Self = serde_json::from_value(doc.clone())?;
    m.check_model()?;
    if ![&m.pack_id, &m.model_id, &m.bundle_id]
      .into_iter()
      .all(|id| valid_id(id))
      || m.request_options["schema_version"] != 2
      || m.request_options["pack_id"] != m.pack_id
    {
      return Err("invalid or mismatched package generation".into());
    }
    if m.sdk.profile != identity::SOC_PROFILE
      || m.sdk.libraries.len() != identity::LIBRARIES.len()
      || identity::LIBRARIES
        .iter()
        .any(|&name| m.sdk.libraries.get(name).is_none_or(|&n| n == 0))
    {
      return Err("missing or invalid SoC SDK identity".into());
    }
    let p = &m.driver_parameters;
    if p.len() != 3
      || p.get("stuckDump") != Some(&1)
      || !matches!(
        (
          p.get("contiguousBase").copied(),
          p.get("contiguousSize").copied()
        ),
        (Some(0x60000000), Some(0x90000000))
          | (Some(0x68000000), Some(0x88000000))
          | (Some(0x70000000), Some(0x80000000))
      )
      || !(32..=512).contains(&m.linux_memory_reserve_mib)
    {
      return Err("unrecognized SoC pool or memory reserve".into());
    }
    let mut total = 0u64;
    for (name, entry) in &m.files {
      let valid = match name.as_str() {
        PROGRAM | SUPERVISOR => entry.executable && entry.bytes >= 20,
        _ if entry.executable => false,
        INDEX | WEIGHTS | WEIGHT_MANIFEST => entry.bytes > 0,
        "model/verified-prefill-cache.txt" | "model/cache-producer.bin" => false,
        _ if name.starts_with("model/verify-cache/") => false,
        _ if name.starts_with("model/") || name.starts_with("runtime/") => true,
        _ => name
          .strip_prefix("request/")
          .is_some_and(|file| REQUEST_FILES.contains(&file) && entry.bytes > 0),
      };
      if !safe_relative(name) || !valid {
        return Err(format!("invalid or retired payload path: {name}").into());
      }
      total = total
        .checked_add(entry.bytes)
        .ok_or("payload size overflow")?;
    }
    if total != m.payload_bytes {
      return Err("incorrect declared payload size".into());
    }
    for name in [
      PROGRAM,
      SUPERVISOR,
      INDEX,
      WEIGHTS,
      WEIGHT_MANIFEST,
      "model/model-id.txt",
    ] {
      if !m.files.contains_key(name) {
        return Err(format!("missing listed payload {name}").into());
      }
    }
    for name in REQUEST_FILES {
      if !m.files.contains_key(&format!("request/{name}")) {
        return Err(format!("missing request file {name}").into());
      }
    }
    Ok(m)
  }

  fn model_files(&self, dir: &str) -> BTreeMap<&str, &Entry> {
    let prefix = format!("{dir}/");
    self
      .files
      .iter()
      .filter(|(name, _)| name.starts_with(&prefix))
      .map(|(name, entry)| (name.as_str(), entry))
      .collect()
  }

  fn share(&self, other: &Self) -> &[&'static str] {
    if self.pack_id != other.pack_id
      || self.model_family != other.model_family
      || self.sdk != other.sdk
      || self.model_files("weights") != other.model_files("weights")
    {
      return &[];
    }
    if self.model_id == other.model_id && self.model_files("model") == other.model_files("model") {
      &MODEL_DIRS
    } else {
      &MODEL_DIRS[..1]
    }
  }

  pub fn check_sdk(&self, loaded: bool) -> Result<()> {
    let root = Path::new(SDK);
    for (name, size) in &self.sdk.libraries {
      let meta = root.join(name).metadata()?;
      if !meta.is_file() || meta.len() != *size as u64 {
        return Err(format!("installed SDK library differs: {name}").into());
      }
    }
    let mut module = File::open(root.join("galcore.ko"))?;
    let mut header = [0; 100];
    module.read_exact(&mut header)?;
    let note = loaded
      .then(|| fs::read("/sys/module/galcore/notes/.note.gnu.build-id"))
      .transpose()?;
    identity::check_soc_driver(module.metadata()?.len(), &header, note.as_deref())
  }
}

fn inventory(root: &Path, dir: &Path, names: &mut BTreeSet<String>) -> Result<()> {
  if !dir.symlink_metadata()?.is_dir() {
    return Err("expected real deployment directory".into());
  }
  for e in fs::read_dir(dir)? {
    let e = e?;
    let path = e.path();
    let kind = e.file_type()?;
    if kind.is_dir() {
      inventory(root, &path, names)?;
    } else if kind.is_file() {
      let name = path
        .strip_prefix(root)?
        .to_str()
        .ok_or("non-UTF-8 package path")?;
      names.insert(name.to_owned());
    } else {
      return Err(format!("links and special files forbidden: {}", path.display()).into());
    }
  }
  Ok(())
}

pub struct Package {
  pub root: PathBuf,
  pub doc: Value,
  pub manifest: Manifest,
  pub request: Request,
  pub request_metadata: Value,
  shared: BTreeMap<String, PathBuf>,
  receipt: Value,
}

fn payload_path(root: &Path, shared: &BTreeMap<String, PathBuf>, name: &str) -> PathBuf {
  let top = name.split('/').next().unwrap_or_default();
  shared.get(top).map_or(root, PathBuf::as_path).join(name)
}

fn sibling(root: &Path, name: &str) -> Result<PathBuf> {
  let parent = root.parent().ok_or("missing deployment parent")?;
  if !safe_name(name) {
    return Err("invalid deployment sibling".into());
  }
  let source = parent.join(name);
  if source == root || source.canonicalize()? != source {
    return Err("unsafe deployment source".into());
  }
  Ok(source)
}

impl Package {
  pub fn local(root: &Path) -> Result<Self> {
    Self::open(root, false, false)
  }

  fn open(root: &Path, deployed: bool, sharing: bool) -> Result<Self> {
    let mut names = BTreeSet::new();
    inventory(root, root, &mut names)?;
    names.remove(MANIFEST);
    let manifest_stamp = stamp(&root.join(MANIFEST))?;
    let doc = read(&root.join(MANIFEST))?;
    let manifest = Manifest::parse(&doc)?;
    let mut shared = BTreeMap::new();
    let mut stamps = BTreeMap::new();
    if deployed {
      names.remove(RECEIPT);
    }
    if sharing && names.remove(SOURCE) {
      let record = read(&root.join(SOURCE))?;
      let name = record["sibling"].as_str().ok_or("missing source sibling")?;
      let source = sibling(root, name)?;
      let package = Self::open(&source, true, false)?;
      package.require_receipt()?;
      let dirs = manifest.share(&package.manifest);
      if dirs.is_empty()
        || record["directories"] != json!(dirs)
        || record["bundle_id"] != package.manifest.bundle_id
        || record["receipt"] != stamp(&source.join(RECEIPT))?
      {
        return Err("shared package or deployment receipt changed".into());
      }
      for &dir in dirs {
        if root.join(dir).try_exists()? {
          return Err("deployment shadows shared data".into());
        }
        for file in manifest.model_files(dir).keys() {
          names.insert((*file).to_owned());
        }
        shared.insert(dir.to_owned(), source.clone());
      }
      stamps.insert(SOURCE.to_owned(), stamp(&root.join(SOURCE))?);
    }
    if names.iter().ne(manifest.files.keys()) {
      return Err("NP101 deployment inventory differs".into());
    }
    let path = |name: &str| payload_path(root, &shared, name);
    for (name, item) in &manifest.files {
      let state = stamp(&path(name))?;
      let mode = state[7].as_u64().ok_or("missing file mode")?;
      if state[2] != item.bytes || item.executable != (mode & 0o111 != 0) {
        return Err(format!("size or executable permission differs: {name}").into());
      }
      stamps.insert(name.clone(), state);
    }
    for name in [PROGRAM, SUPERVISOR] {
      elf(&root.join(name))?;
    }
    let mut index = BufReader::new(File::open(path(INDEX))?);
    let mut line = String::new();
    index.read_line(&mut line)?;
    if line.trim_end() != format!("specferry-np101-weights 2 {}", manifest.pack_id) {
      return Err("weight index generation differs".into());
    }
    let weights = read(&path(WEIGHT_MANIFEST))?;
    if weights["format"] != "specferry-np101-weights-v2"
      || weights["status"] != "complete"
      || weights["repo_id"] != MODEL_ID
      || weights["revision"] != REVISION
      || weights["pack_id"] != manifest.pack_id
      || weights["files"]["weights.bin"]["bytes"] != manifest.files[WEIGHTS].bytes
      || weights["files"]["weights.index"]["bytes"] != manifest.files[INDEX].bytes
    {
      return Err("Qwen weight identity, manifest or file sizes differ from package".into());
    }
    if read(&root.join(REQUEST))? != manifest.request_options {
      return Err("requested execution plan differs from publication".into());
    }
    let request = root.join("request");
    let metadata = read(&request.join("request.json"))?;
    if metadata["schema_version"] != 2
      || metadata["repo_id"] != MODEL_ID
      || metadata["revision"] != REVISION
      || metadata["target"] != "soc"
      || metadata["pack_id"] != manifest.pack_id
    {
      return Err("Qwen request identity differs from publication".into());
    }
    if fs::read_to_string(path("model/model-id.txt"))? != format!("{}\n", manifest.model_id) {
      return Err("Qwen graph generation differs from publication".into());
    }
    let request = Request::read(&request, "soc")?;
    if request.pack_id != manifest.pack_id {
      return Err("Qwen execution request differs from publication".into());
    }
    // The host also needs to open the local bundle to collect evidence after a failed run.
    if deployed {
      request.check_inputs(&metadata)?;
    }
    let receipt = json!({"schema_version":2,"bundle_id":manifest.bundle_id,
      "pack_id":manifest.pack_id,"model_id":manifest.model_id,
      "manifest":manifest_stamp,"files":stamps});
    Ok(Self {
      root: root.to_owned(),
      doc,
      manifest,
      request,
      request_metadata: metadata,
      shared,
      receipt,
    })
  }

  pub fn path(&self, name: &str) -> PathBuf {
    payload_path(&self.root, &self.shared, name)
  }

  fn require_receipt(&self) -> Result<()> {
    if read(&self.root.join(RECEIPT))? != self.receipt {
      return Err("deployment metadata changed, verification required".into());
    }
    Ok(())
  }

  pub fn deployed(root: &Path, expected: &Value, verify: bool) -> Result<Self> {
    if root.canonicalize()? != root {
      return Err("expected direct board deployment".into());
    }
    let package = Self::open(root, true, true)?;
    if package.doc != *expected {
      return Err("requested bundle differs from deployment".into());
    }
    package.manifest.check_sdk(!verify)?;
    if verify {
      if Self::open(root, true, true)?.receipt != package.receipt {
        return Err("deployment changed during verification".into());
      }
      save(&root.join(RECEIPT), &package.receipt)?;
    } else {
      package.require_receipt()?;
    }
    Ok(package)
  }

  pub fn command(&self, out: &Path) -> Result<Vec<OsString>> {
    self.manifest.check_model()?;
    let args = [
      self.root.join(PROGRAM),
      self.path("weights"),
      self.path("model"),
      self.root.join("request"),
      out.join("native"),
    ];
    Ok(args.into_iter().map(PathBuf::into_os_string).collect())
  }
}

/// Prefer a self-contained sibling with the exact model and weight publications.
/// A shared directory is never hardlinked, chained through other bundles, or shadowed.
pub fn reuse(root: &Path, expected: &Value, sources: &[String]) -> Result<Vec<String>> {
  if root.canonicalize()? != root
    || read(&root.join(MANIFEST))? != *expected
    || root.join(SOURCE).try_exists()?
    || root.join(RECEIPT).try_exists()?
  {
    return Err("invalid staging directory".into());
  }
  let manifest = Manifest::parse(expected)?;
  let mut best = None;
  let mut count = 0;
  for name in sources {
    let source = sibling(root, name)?;
    let original = Package::open(&source, true, false)?;
    original.require_receipt()?;
    let dirs = manifest.share(&original.manifest);
    if dirs.len() > count {
      count = dirs.len();
      let files = dirs
        .iter()
        .flat_map(|dir| manifest.model_files(dir).into_keys())
        .map(str::to_owned)
        .collect::<Vec<_>>();
      let record = json!({"sibling":name,"bundle_id":original.manifest.bundle_id,
          "directories":dirs,"receipt":stamp(&source.join(RECEIPT))?});
      best = Some((files, record));
      if count == MODEL_DIRS.len() {
        break;
      }
    }
  }
  if let Some((files, record)) = best {
    save(&root.join(SOURCE), &record)?;
    Ok(files)
  } else {
    Ok(Vec::new())
  }
}

#[cfg(test)]
#[path = "../../../tests/unit/tools/np101_package.rs"]
mod tests;
