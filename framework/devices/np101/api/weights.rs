use super::{
  add_tensor, dtype_bytes, parse_dtype, parse_shape, retain_tensor, Context, DataType, Graph,
  Result, TensorId, TensorSpec,
};
use specferry_inference::{artifacts::valid_id, fp16, sdk_timing::sdk_call};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::rc::Rc;

pub(super) const CHUNK_LIMIT: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct WeightRecord {
  pub name: String,
  pub spec: TensorSpec,
  pub offset: usize,
  pub bytes: usize,
}

fn open_payload(root: &Path, name: &str) -> Result<File> {
  let file = File::options()
    .read(true)
    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
    .open(root.join(name))?;
  if !file.metadata()?.is_file() {
    return Err(format!("weight pack requires a regular {name}").into());
  }
  Ok(file)
}

fn number(field: &str) -> Result<usize> {
  if field.is_empty() || !field.bytes().all(|c| c.is_ascii_digit()) {
    return Err("invalid weight offset or size".into());
  }
  Ok(field.parse()?)
}

#[derive(Debug)]
pub struct WeightStore {
  file: File,
  pack_id: String,
  records: Vec<WeightRecord>,
  names: BTreeMap<String, usize>,
  identity: Rc<()>,
}

impl WeightStore {
  pub fn new(directory: impl AsRef<Path>) -> Result<Self> {
    let root = directory.as_ref().canonicalize()?;
    let file = open_payload(&root, "weights.bin")?;
    let file_bytes = usize::try_from(file.metadata()?.len())?;
    let index = open_payload(&root, "weights.index")?;
    let mut lines = BufReader::new(index).lines();
    let header = lines.next().ok_or("missing weight index header")??;
    let pack_id = header
      .strip_prefix("specferry-np101-weights 2 ")
      .filter(|id| valid_id(id))
      .ok_or("unsupported weight index or missing package ID")?;
    let mut records = Vec::new();
    let mut names = BTreeMap::new();
    let mut end = 0usize;
    for line in lines {
      let line = line?;
      let fields: Vec<_> = line.split_ascii_whitespace().collect();
      let &[name, dtype, shape, start, size] = fields.as_slice() else {
        return Err("invalid weight index record".into());
      };
      if !name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"_.-/".contains(&c))
        || names.insert(name.to_owned(), records.len()).is_some()
      {
        return Err(format!("invalid or duplicate weight name: {name}").into());
      }
      let dtype = parse_dtype(dtype)?;
      if !matches!(dtype, DataType::Float16 | DataType::Float32) {
        return Err("weight pack only supports FP16/FP32".into());
      }
      let spec = TensorSpec {
        dtype,
        shape: parse_shape(shape)?,
      };
      let (offset, bytes) = (number(start)?, number(size)?);
      if end.checked_next_multiple_of(64) != Some(offset)
        || offset > file_bytes
        || bytes > file_bytes - offset
        || bytes != spec.bytes()?
      {
        return Err(format!("invalid weight dimensions or range: {name}").into());
      }
      end = offset + bytes;
      records.push(WeightRecord {
        name: name.to_owned(),
        spec,
        offset,
        bytes,
      });
    }
    if records.is_empty() || end != file_bytes {
      return Err("empty weight index or unaccounted payload bytes".into());
    }
    Ok(Self {
      file,
      pack_id: pack_id.to_owned(),
      records,
      names,
      identity: Rc::new(()),
    })
  }

  pub fn pack_id(&self) -> &str {
    &self.pack_id
  }

  pub fn records(&self) -> &[WeightRecord] {
    &self.records
  }

  pub fn find(&self, name: &str) -> Result<&WeightRecord> {
    self
      .names
      .get(name)
      .map(|&i| &self.records[i])
      .ok_or_else(|| format!("unknown weight: {name}").into())
  }

  fn check_record(&self, record: &WeightRecord) -> Result<()> {
    if !std::ptr::eq(self.find(&record.name)?, record) {
      return Err("weight record does not belong to this store".into());
    }
    Ok(())
  }

  pub fn read(&self, record: &WeightRecord, offset: usize, bytes: usize) -> Result<Vec<u8>> {
    self.check_record(record)?;
    if offset > record.bytes || bytes > record.bytes - offset || bytes > CHUNK_LIMIT {
      return Err("weight read exceeds record or 8 MiB chunk limit".into());
    }
    let mut result = vec![0; bytes];
    self
      .file
      .read_exact_at(&mut result, (record.offset + offset) as u64)?;
    Ok(result)
  }
}

/// Offsets always refer to the source representation, including widened chunks.
pub fn prepare_weight_chunk(
  store: &WeightStore,
  record: &WeightRecord,
  target: TensorSpec,
  offset: usize,
) -> Result<Vec<u8>> {
  sdk_call("weight_prepare", || {
    let dtype = record.spec.dtype;
    if dtype != target.dtype && !(dtype == DataType::Float16 && target.dtype == DataType::Float32) {
      return Err("unsupported weight conversion".into());
    }
    if offset % dtype_bytes(dtype) != 0 {
      return Err("weight chunk offset is not aligned to the source dtype".into());
    }
    let bytes = TensorSpec {
      dtype,
      shape: target.shape,
    }
    .bytes()?;
    let source = sdk_call("weight_read", || store.read(record, offset, bytes))?;
    if target.dtype == dtype {
      return Ok(source);
    }
    let mut result = Vec::with_capacity(target.bytes()?);
    for word in source.chunks_exact(2) {
      let fp = fp16::to_float(u16::from_le_bytes([word[0], word[1]]));
      result.extend_from_slice(&fp.to_le_bytes());
    }
    Ok(result)
  })
}

type WeightKey = (String, usize, TensorSpec);

struct Bank {
  storage: Graph,
  source: RefCell<Option<Rc<()>>>,
  tensors: RefCell<BTreeMap<WeightKey, TensorId>>,
  bytes: Cell<usize>,
}

#[derive(Clone)]
pub struct WeightBank(Rc<Bank>);

impl WeightBank {
  pub fn new(context: &Context) -> Result<Self> {
    Ok(Self(Rc::new(Bank {
      storage: Graph::new(context, 1024, 0)?,
      source: RefCell::default(),
      tensors: RefCell::default(),
      bytes: Cell::new(0),
    })))
  }

  fn ensure_loaded(
    &self,
    store: &WeightStore,
    record: &WeightRecord,
    spec: TensorSpec,
    offset: usize,
  ) -> Result<TensorId> {
    store.check_record(record)?;
    let mut source = self.0.source.borrow_mut();
    let owner = source.get_or_insert_with(|| store.identity.clone());
    if !Rc::ptr_eq(owner, &store.identity) {
      return Err("shared weight bank source differs".into());
    }
    let key = (record.name.clone(), offset, spec);
    if let Some(id) = self.0.tensors.borrow().get(&key) {
      return Ok(*id);
    }
    let data = prepare_weight_chunk(store, record, spec, offset)?;
    // Retained OpenVX references require ordinary SDK storage. The application
    // never modifies these tensors after construction.
    let id = add_tensor(&self.0.storage, spec, false, &data)
      .map_err(|e| format!("shared weight {} at {offset}: {e}", record.name))?;
    self.0.tensors.borrow_mut().insert(key, id);
    self.0.bytes.set(self.0.bytes.get() + data.len());
    Ok(id)
  }

  pub fn preload(
    &self,
    store: &WeightStore,
    record: &WeightRecord,
    spec: TensorSpec,
    offset: usize,
  ) -> Result<()> {
    self.ensure_loaded(store, record, spec, offset)?;
    Ok(())
  }

  pub fn bind(
    &self,
    graph: &Graph,
    store: &WeightStore,
    record: &WeightRecord,
    spec: TensorSpec,
    offset: usize,
  ) -> Result<TensorId> {
    let id = self.ensure_loaded(store, record, spec, offset)?;
    retain_tensor(&self.0.storage, id, graph)
      .map_err(|e| format!("shared weight bind {} at {offset}: {e}", record.name).into())
  }

  pub fn payload_bytes(&self) -> usize {
    self.0.bytes.get()
  }
}
