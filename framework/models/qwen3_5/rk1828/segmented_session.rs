use super::*;
use std::ffi::OsString;

pub const USAGE: &str = concat!(
  "Usage: specferry_rk1828_qwen_segmented_session FIRST_CARD ",
  "SECOND_CARD DIRECTORY PROMPT_IDS MAX_NEW"
);

pub fn run(args: &[OsString]) -> Result<()> {
  let [first, second, directory, ids, limit] = args else {
    return Err(USAGE.into());
  };
  let root = Path::new(directory);
  let spec = qwen::model(root.join("Qwen3.5-9B-llm.embed.bin"), 4096, 57344);
  let packages = [first, second]
    .into_iter()
    .enumerate()
    .map(|(i, device)| {
      let stem = format!("Qwen3.5-9B-llm_seg{i}");
      let parts = (0..5).map(|n| root.join(format!("{stem}-{n}"))).collect();
      Package {
        device,
        model: root.join(format!("{stem}.rknn")),
        weights: Weights::Stream(parts, [2419500544, 2511980032][i]),
        external: None,
      }
    })
    .collect::<Vec<_>>();
  spec.run(
    &packages,
    &mut spec.requests(ids)?,
    positive(limit)?,
    1,
    None,
  )
}
