use super::*;
use std::ffi::OsString;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_qwen_session [--c2048] DEVICE MODEL ",
  "WEIGHT EMBEDDING (PROMPT_IDS MAX_NEW [REQUEST_INDEX] | --inspect-config)"
);

pub(super) fn model(embedding: PathBuf, width: u32, capacity: usize) -> Model {
  Model {
    bos: None,
    embedding,
    width,
    capacity,
    vocabulary: 248320,
    linefeed: 198,
    stops: &[248046, 248044],
  }
}

pub fn run(args: &[OsString]) -> Result<()> {
  let extended = args.first().is_some_and(|s| s == "--c2048");
  let [device, path, weights, embedding, request @ ..] = &args[extended as usize..] else {
    return Err(USAGE.into());
  };
  let spec = model(embedding.into(), 1024, if extended { 2048 } else { 512 });
  let package = Package {
    device,
    model: path.into(),
    weights: Weights::File(weights.into()),
    external: None,
  };
  let [ids, limit, index @ ..] = request else {
    return match request {
      [flag] if flag == "--inspect-config" => spec.inspect(&[package]),
      _ => Err(USAGE.into()),
    };
  };
  let mut requests = spec.requests(ids)?;
  let n = match index {
    [] if requests.len() == 1 => 1,
    [i] => positive(i)?,
    _ => return Err("Select one existing request line".into()),
  };
  let request = requests.get_mut(n - 1).ok_or("Missing request line")?;
  spec.run(
    &[package],
    std::slice::from_mut(request),
    positive(limit)?,
    n,
    None,
  )
}
