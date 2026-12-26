use super::*;
use std::ffi::OsString;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_qwen_segmented_session [--local-9b] FIRST_CARD ",
  "SECOND_CARD DIRECTORY (PROMPT_IDS MAX_NEW | --inspect-config)"
);

pub fn run(args: &[OsString]) -> Result<()> {
  let local = args.first().is_some_and(|s| s == "--local-9b");
  let [first, second, directory, request @ ..] = &args[local as usize..] else {
    return Err(USAGE.into());
  };
  let root = Path::new(directory);
  let manifest = local
    .then(|| inputs::Manifest::open(root, "qwen35-9b"))
    .transpose()?;
  let capacity = manifest.as_ref().map_or(57344, |m| m.capacity);
  let spec = qwen::model(root.join("Qwen3.5-9B-llm.embed.bin"), 4096, capacity);
  let packages = [first, second]
    .into_iter()
    .enumerate()
    .map(|(i, device)| {
      if let Some(manifest) = &manifest {
        return manifest.package(root, device, i);
      }
      let stem = format!("Qwen3.5-9B-llm_seg{i}");
      let parts = (0..5).map(|n| root.join(format!("{stem}-{n}"))).collect();
      Ok(Package {
        device,
        model: root.join(format!("{stem}.rknn")),
        weights: Weights::Stream(parts, [2419500544, 2511980032][i]),
        external: None,
      })
    })
    .collect::<Result<Vec<_>>>()?;
  let [ids, limit] = request else {
    return match request {
      [flag] if flag == "--inspect-config" => spec.inspect(&packages),
      _ => Err(USAGE.into()),
    };
  };
  spec.run(
    &packages,
    &mut spec.requests(ids)?,
    positive(limit)?,
    1,
    None,
  )
}
