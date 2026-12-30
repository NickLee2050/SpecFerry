//! Stream the two pinned BF16 embedding tables verbatim. Only RoPE needs Transformers.
use super::*;
use crate::common::{child, sha256_file};
use std::io::{Read, Seek, SeekFrom};

const PREFIX: &str = "model.layers.1.ple.ple_embedding.";
const FIRST: &str = "model-00001-of-00005.safetensors";
const LAST: &str = "model-00005-of-00005.safetensors";

#[derive(Args)]
pub struct Qwen4Inputs {
  /// Local Qwen4-9B-A3B checkpoint.
  #[arg(long)]
  pub(in crate::deploy) source: PathBuf,
  /// Directory of rotary-cos.f16 and rotary-sin.f16 from the pinned reference.
  #[arg(long)]
  pub(in crate::deploy) rotary: PathBuf,
  /// New directory for the assets and assets.json.
  #[arg(long)]
  pub(in crate::deploy) output: PathBuf,
  #[arg(long, default_value_t = 128)]
  pub(in crate::deploy) capacity: u64,
  /// Verified base assets.json for a rotary-only update.
  #[arg(long)]
  pub(in crate::deploy) reuse_assets: Option<PathBuf>,
}

pub(in crate::deploy) fn shard_header(file: &mut File) -> Result<(u64, BTreeMap<String, Value>)> {
  let mut buf = [0; 8];
  file.read_exact(&mut buf)?;
  let size = u64::from_le_bytes(buf);
  let payload = file
    .metadata()?
    .len()
    .checked_sub(8)
    .ok_or("Truncated safetensors")?;
  if !(2..=payload.min(100 * 1024 * 1024)).contains(&size) {
    return Err("Invalid safetensors header length".into());
  }
  let mut header = vec![0; size as usize];
  file.read_exact(&mut header)?;
  let mut fields: BTreeMap<String, Value> = serde_json::from_slice(&header)?;
  fields.remove("__metadata__");
  Ok((size + 8, fields))
}

fn seek_tensor(
  shard: &mut File,
  base: u64,
  fields: &BTreeMap<String, Value>,
  name: &str,
  dtype: &str,
  dims: &[u64],
) -> Result<u64> {
  let entry = fields.get(name).ok_or_else(|| format!("Missing {name}"))?;
  let [start, end]: [u64; 2] = serde_json::from_value(entry["data_offsets"].clone())?;
  let size = if dtype == "I64" { 8u64 } else { 2u64 };
  let bytes = dims
    .iter()
    .try_fold(size, |n, &d| n.checked_mul(d))
    .filter(|&n| n > 0)
    .ok_or("Invalid tensor size")?;
  if entry["shape"] != json!(dims)
    || entry["dtype"] != dtype
    || end.checked_sub(start) != Some(bytes)
    || end > shard.metadata()?.len() - base
  {
    return Err(format!("Unexpected tensor layout for {name}").into());
  }
  shard.seek(SeekFrom::Start(base + start))?;
  Ok(bytes)
}

/// Copy BF16 values verbatim without materializing the table in the host tensor framework.
pub(in crate::deploy) fn copy_table(
  shard: &mut File,
  base: u64,
  fields: &BTreeMap<String, Value>,
  key: &str,
  shape: &[u64; 2],
  out: &Path,
) -> Result<()> {
  let bytes = seek_tensor(shard, base, fields, key, "BF16", shape)?;
  if std::io::copy(
    &mut Read::by_ref(shard).take(bytes),
    &mut File::create_new(out)?,
  )? != bytes
  {
    return Err("Incomplete embedding table".into());
  }
  Ok(())
}

fn extract(source: &Path, dir: &Path, shards: &Value) -> Result<()> {
  for (file, key, shape, out) in [
    (
      FIRST,
      format!("{PREFIX}ngram_embedding.shard_0.weight"),
      [1185792, 128],
      INPUTS[1],
    ),
    (
      LAST,
      "model.embed_tokens.weight".into(),
      [248320, 2048],
      INPUTS[0],
    ),
  ] {
    let path = child(source, file)?;
    if shards[file] != sha256_file(&path)? {
      return Err(format!("Checkpoint digest mismatch for {file}").into());
    }
    let mut shard = File::open(path)?;
    let (base, fields) = shard_header(&mut shard)?;
    copy_table(&mut shard, base, &fields, &key, &shape, &dir.join(out))?;
    if file == FIRST {
      for (field, len, dest) in [
        ("layer_multipliers", 3, INPUTS[2]),
        ("ngram_heads_vocab_sizes", 16, INPUTS[3]),
        ("ngram_heads_offsets", 16, INPUTS[4]),
      ] {
        seek_tensor(
          &mut shard,
          base,
          &fields,
          &format!("{PREFIX}{field}"),
          "I64",
          &[len],
        )?;
        let mut values = Vec::new();
        for _ in 0..len {
          let mut bytes = [0; 8];
          shard.read_exact(&mut bytes)?;
          values.push(i64::from_le_bytes(bytes).to_string());
        }
        writeln!(File::create_new(dir.join(dest))?, "{}", values.join(" "))?;
      }
    }
  }
  Ok(())
}

impl Qwen4Inputs {
  pub(in crate::deploy) fn run(&self) -> Result<Report> {
    let source = self.source.canonicalize()?;
    let rotary = self.rotary.canonicalize()?;
    let config = metadata(&child(&source, "config.json")?)?;
    let capacity = self.capacity;
    if config["hidden_size"] != 2048
      || config["num_experts"] != 48
      || config["num_experts_per_tok"] != 8
      || !matches!(capacity, 128 | 512 | 1024 | 2048)
    {
      return Err("Unsupported Qwen4 routing configuration, embedding width or capacity".into());
    }
    let shards = json!({
      (FIRST):"105d17279011a08d4a428f14aa19255d10d3278db5bd890726ab6a52b2d353f9",
      (LAST):"f19fcd57648aa7b55a848348d8f541ef2e4512e2e7c76d19799da0540f77bcc1"
    });
    let count = publish(&self.output, |dir| {
      let mut payload = json!({});
      let start = if let Some(path) = &self.reuse_assets {
        let mut prior = metadata(path)?;
        if !source.join(".verified").is_file()
          || prior["checkpoint_revision"] != REVISION
          || prior["checkpoint_shards"] != shards
          || prior["assets"].as_object().map(|a| a.len()) != Some(INPUTS.len())
          || INPUTS.iter().any(|k| prior["assets"][*k].is_null())
        {
          return Err("Incompatible verified Qwen4 input assets".into());
        }
        payload = prior["assets"].take();
        5
      } else {
        0
      };
      for &name in &INPUTS[5..] {
        let path = child(&rotary, name)?;
        if path.metadata()?.len() != capacity * 64 * 2 {
          return Err("Invalid rotary dimensions".into());
        }
        let data = fs::read(path)?;
        if data.len() as u64 != capacity * 64 * 2
          || data
            .chunks_exact(2)
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 == 0x7c00)
        {
          return Err("Invalid or non-finite FP16 rotary table".into());
        }
        fs::write(dir.join(name), data)?;
      }
      if start == 0 {
        extract(&source, dir, &shards)?;
      }
      for &name in &INPUTS[start..] {
        let path = dir.join(name);
        payload[name] = json!({"bytes":path.metadata()?.len(),"sha256":sha256_file(&path)?});
      }
      let info = json!({"checkpoint_revision":REVISION,"checkpoint_shards":shards,
          "capacity":capacity,"assets":payload});
      writeln!(File::create_new(dir.join("assets.json"))?, "{info:#}")?;
      assets(dir, capacity)?;
      Ok(INPUTS.len() - start + 1)
    })?;
    Ok(report(&self.output, count))
  }
}
