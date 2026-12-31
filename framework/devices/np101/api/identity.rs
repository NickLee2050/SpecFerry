//! SDK and driver metadata checks shared by deployment and the board runtime.
//! This module has no device library dependency.
use specferry_inference::Result;

pub const EP_PROFILE: &str = "F53A3E6EFBB7D0FD7D4617C";
pub const SOC_PROFILE: &str = "np101-soc-riscv64";

pub const LIBRARIES: [&str; 5] = [
  "libovxlib.so",
  "libOpenVX.so",
  "libGAL.so",
  "libArchModelSw.so",
  "libNNArchPerf.so",
];

pub fn check_soc_driver(bytes: u64, header: &[u8; 100], loaded: Option<&[u8]>) -> Result<()> {
  // Both accepted vendor ELF64 relocatables put the 36-byte GNU build note
  // immediately after the ELF header. Read existing metadata only.
  let expected = match bytes {
    24_972_960 => "d5c2d18874d22bb2057af7848ec4eb6dc7c5de0f",
    20_890_032 => "dc07de5fb74b1c60d0c5e3d4a59a9c1f6d6c96cb",
    _ => return Err("unsupported galcore module size".into()),
  };
  if &header[..7] != b"\x7fELF\x02\x01\x01"
    || header[16..20] != [1, 0, 243, 0]
    || header[64..80] != [4, 0, 0, 0, 20, 0, 0, 0, 3, 0, 0, 0, b'G', b'N', b'U', 0]
    || loaded.is_some_and(|note| note != &header[64..])
    || header[80..]
      .iter()
      .map(|b| format!("{b:02x}"))
      .collect::<String>()
      != expected
  {
    return Err("loaded SoC driver and accepted galcore build metadata differ".into());
  }
  Ok(())
}
