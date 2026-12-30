//! CPU-only SDK fixture for RK1828 graph ownership, state and borrowing.
use crate::sdk::*;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};

static CONTEXTS: AtomicUsize = AtomicUsize::new(0);
static BUFFERS: AtomicUsize = AtomicUsize::new(0);
static RANGES: AtomicUsize = AtomicUsize::new(0);
static LAST_OUTPUT: AtomicUsize = AtomicUsize::new(0);
static BORROWS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct Model {
  cores: u32,
  first: u32,
  inputs: Vec<rknn3_tensor_attr>,
  outputs: Vec<rknn3_tensor_attr>,
}

fn tensor(name: &str, count: u32, dtype: rknn3_tensor_type) -> rknn3_tensor_attr {
  let mut attr = rknn3_tensor_attr {
    dtype,
    n_dims: 1,
    n_stride: 1,
    n_elems: count,
    aligned_size: count as u64 * if dtype == RKNN3_TENSOR_FLOAT16 { 2 } else { 4 },
    layout: RKNN3_TENSOR_UNDEFINED,
    qnt_type: RKNN3_TENSOR_QNT_NONE,
    ..Default::default()
  };
  for (target, byte) in attr.name.iter_mut().zip(name.bytes()) {
    *target = byte as c_char;
  }
  attr.shape[0] = count;
  attr.stride[0] = 1;
  attr
}

impl Model {
  fn configure(&mut self, name: &str, capacity: u32) {
    const HALF: rknn3_tensor_type = RKNN3_TENSOR_FLOAT16;
    self.cores = 1;
    let hidden = tensor("hidden", 1024, HALF);
    if name.starts_with("handoff") {
      self.first = if name == "handoff-wrong-core" { 2 } else { 0 };
      self.cores = if name == "handoff-consumer" { 2 } else { 1 };
      self.inputs = vec![tensor("hidden", 4, HALF), tensor("residual", 4, HALF)];
      self.outputs.push(tensor("next", 4, HALF));
      if name == "handoff-padded" {
        self.outputs[0].stride[0] = 2;
      }
      if name == "handoff-short" {
        self.outputs[0].aligned_size = 6;
      }
    } else if name == "head" {
      self.cores = 8;
      self.inputs.push(hidden);
      self.outputs.push(tensor("id", 1, RKNN3_TENSOR_INT32));
      self.outputs.push(tensor("logits", 248320, HALF));
    } else if name == "embed" {
      self.first = 6;
      self.inputs.push(tensor("weight", 128 * 1024, HALF));
      self.inputs.push(tensor("selector", 128, HALF));
      self.outputs.push(hidden);
    } else if let Some(index) = name.strip_prefix("embed-") {
      self.first = index.parse().unwrap();
      self.inputs.push(tensor("token", 1, RKNN3_TENSOR_INT32));
      self.outputs.push(hidden);
    } else {
      let layers = if let Some(stage) = name.strip_prefix("stage") {
        let index = stage.parse::<u32>().unwrap();
        self.first = 2 * (index % 4);
        index * 4..index * 4 + 4
      } else {
        if capacity == 512 {
          self.cores = 2;
        }
        0..24
      };
      self.inputs.push(hidden);
      self.inputs.push(tensor("cos", 64, HALF));
      self.inputs.push(tensor("sin", 64, HALF));
      self.inputs.push(tensor("mask", capacity, HALF));
      self.inputs.push(tensor("slot", capacity, HALF));
      self.outputs.push(tensor("next", 1024, HALF));
      for layer in layers {
        let mut pair = |name, count, dtype| {
          self
            .inputs
            .push(tensor(&format!("L{layer}_past_{name}"), count, dtype));
          self
            .outputs
            .push(tensor(&format!("L{layer}_present_{name}"), count, dtype));
        };
        if layer % 4 == 3 {
          pair("key", 512 * capacity, HALF);
          pair("value", 512 * capacity, HALF);
        } else {
          pair("recurrent", 16 * 128 * 128, RKNN3_TENSOR_FLOAT32);
          pair("convolution", 6144 * 4, HALF);
        }
      }
    }
  }
}

pub(super) unsafe fn rknn3_init(
  context: *mut rknn3_context,
  options: *mut rknn3_init_extend,
) -> i32 {
  if options.is_null()
    || (*options).device_id.is_null()
    || !matches!(
      CStr::from_ptr((*options).device_id).to_bytes(),
      b"mock" | b"mock-other"
    )
  {
    return -1;
  }
  *context = Box::into_raw(Box::<Model>::default()) as rknn3_context;
  CONTEXTS.fetch_add(1, Ordering::Relaxed);
  0
}

pub(super) unsafe fn rknn3_load_model_from_path(
  context: rknn3_context,
  model: *const c_char,
  _: *const c_char,
) -> i32 {
  let path = Path::new(CStr::from_ptr(model).to_str().unwrap());
  let name = path
    .parent()
    .unwrap()
    .file_name()
    .unwrap()
    .to_str()
    .unwrap();
  let capacity = std::fs::read_to_string(path)
    .unwrap()
    .trim()
    .parse()
    .unwrap();
  (*(context as *mut Model)).configure(name, capacity);
  0
}

pub(super) unsafe fn rknn3_model_init(context: rknn3_context, config: *mut rknn3_config) -> i32 {
  let model = &*(context as *const Model);
  if (*config).run_core_mask != ((1 << model.cores) - 1) << model.first {
    return -1;
  }
  0
}

pub(super) unsafe fn rknn3_query(
  context: rknn3_context,
  command: rknn3_query_cmd,
  data: *mut c_void,
  _: u64,
) -> i32 {
  let model = &*(context as *const Model);
  match command {
    RKNN3_QUERY_CORE_NUMBER => *data.cast::<u32>() = model.cores,
    RKNN3_QUERY_IN_OUT_NUM => {
      let count = &mut *data.cast::<rknn3_input_output_num>();
      count.n_input = model.inputs.len() as u32;
      count.n_output = model.outputs.len() as u32;
    }
    RKNN3_QUERY_INPUT_ATTR | RKNN3_QUERY_OUTPUT_ATTR => {
      let attr = &mut *data.cast::<rknn3_tensor_attr>();
      let index = attr.index;
      let ports = if command == RKNN3_QUERY_INPUT_ATTR {
        &model.inputs
      } else {
        &model.outputs
      };
      *attr = ports[index as usize];
      attr.index = index;
    }
    _ => return -1,
  }
  0
}

pub(super) unsafe fn rknn3_create_mem(
  _: rknn3_context,
  size: u64,
  core_id: i32,
  _: rknn3_mem_alloc_flags,
) -> *mut rknn3_tensor_mem {
  let payload = vec![0u8; size as usize].into_boxed_slice();
  BUFFERS.fetch_add(1, Ordering::Relaxed);
  Box::into_raw(Box::new(rknn3_tensor_mem {
    size,
    core_id,
    virt_addr: Box::into_raw(payload).cast(),
    ..Default::default()
  }))
}

pub(super) unsafe fn rknn3_destroy_mem(_: rknn3_context, mem: *mut rknn3_tensor_mem) -> i32 {
  let mem = Box::from_raw(mem);
  let data = ptr::slice_from_raw_parts_mut(mem.virt_addr.cast::<u8>(), mem.size as usize);
  drop(Box::from_raw(data));
  BUFFERS.fetch_sub(1, Ordering::Relaxed);
  0
}

pub(super) unsafe fn rknn3_destroy(context: rknn3_context) -> i32 {
  drop(Box::from_raw(context as *mut Model));
  CONTEXTS.fetch_sub(1, Ordering::Relaxed);
  0
}

pub(super) unsafe fn rknn3_mem_sync(
  _: rknn3_context,
  _: *mut rknn3_tensor_mem,
  _: rknn3_mem_sync_mode,
) -> i32 {
  0
}

pub(super) unsafe fn rknn3_mem_sync_range(
  _: rknn3_context,
  mem: *mut rknn3_tensor_mem,
  mode: rknn3_mem_sync_mode,
  offset: u64,
  len: u64,
) -> i32 {
  if mode != RKNN3_MEMORY_SYNC_TO_DEVICE || (*mem).size != 128 * 2048 || offset != 0 || len != 2048
  {
    return -1;
  }
  RANGES.fetch_add(1, Ordering::Relaxed);
  0
}

pub(super) unsafe fn rknn3_set_shape(_: rknn3_context, _: i32) -> i32 {
  -1
}

pub(super) unsafe fn rknn3_run(
  _: rknn3_context,
  inputs: *const rknn3_tensor,
  n_inputs: u32,
  outputs: *mut rknn3_tensor,
  n_outputs: u32,
) -> i32 {
  let input = slice::from_raw_parts(inputs, n_inputs as usize);
  let output = slice::from_raw_parts(outputs, n_outputs as usize);
  let address = |t: &rknn3_tensor| (*t.mem).virt_addr.cast::<u8>();
  let word = |t: &rknn3_tensor, offset| address(t).add(offset).cast::<u16>().read_unaligned();
  let write = |t: &rknn3_tensor, value| address(t).cast::<u16>().write_unaligned(value);
  let id = word(&input[0], 0);
  match (n_inputs, n_outputs) {
    (1, 2) => {
      if input[0].mem as usize == LAST_OUTPUT.load(Ordering::Relaxed) {
        BORROWS.fetch_add(1, Ordering::Relaxed);
      }
      let token = match id {
        77 => 248046u32,
        78 => 248044,
        _ => id as u32 + 1,
      };
      address(&output[0]).cast::<u32>().write_unaligned(token);
      write(&output[1], id);
    }
    (1, 1) => write(&output[0], id),
    (2, 1) if (*input[1].attr).n_elems == 4 => {
      if id == 99 {
        return -1;
      }
      write(&output[0], id + word(&input[1], 0));
    }
    (2, 1) => {
      let Some(row) = (0..128).find(|&i| word(&input[1], i * 2) == 0x3c00) else {
        return -1;
      };
      write(&output[0], word(&input[0], row * 2048));
    }
    (13, 9) | (53, 49) => {
      let position = word(&input[5], 0);
      let capacity = (*input[3].attr).n_elems as usize;
      for i in 0..capacity {
        let slot = if i == position as usize { 0x3c00 } else { 0 };
        let mask = if i > position as usize { 0xfbff } else { 0 };
        if word(&input[3], i * 2) != mask || word(&input[4], i * 2) != slot {
          return -1;
        }
      }
      for (past, present) in input[5..].iter().zip(&output[1..]) {
        if word(past, 0) != position {
          return -1;
        }
        write(present, position + 1);
      }
      write(&output[0], id);
      LAST_OUTPUT.store(output[0].mem as usize, Ordering::Relaxed);
    }
    _ => return -1,
  }
  0
}

#[cfg(test)]
mod tests {
  use super::{BORROWS, BUFFERS, CONTEXTS, RANGES};
  use crate::qwen35::generate;
  use std::ffi::OsString;
  use std::fs::{self, File};
  use std::os::unix::fs::FileExt;
  use std::path::Path;
  use std::sync::atomic::Ordering;

  static FIXTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());

  fn package(root: &Path, name: &str, capacity: usize) {
    let path = root.join(name);
    fs::create_dir(&path).unwrap();
    fs::write(path.join("model.rknn"), capacity.to_string()).unwrap();
    fs::write(path.join("model.weight"), b"w").unwrap();
  }

  #[test]
  fn fixed_handoff_restores_inputs_on_success_and_failure() {
    use crate::graph::{Graph, Scalar};
    let _guard = FIXTURE.lock().unwrap();
    let root = std::env::temp_dir().join(format!("specferry-handoff-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let open = |name: &str, device: &str, core| {
      package(&root, name, 128);
      Graph::open(device.as_ref(), &root.join(name), 2, 1, core).unwrap()
    };
    let source = open("handoff", "mock", 0);
    let consumer = open("handoff-consumer", "mock", 0);
    let input = source.fixed("hidden", false, 4, Scalar::F16).unwrap();
    let residual = source.fixed("residual", false, 4, Scalar::F16).unwrap();
    let hidden = source.fixed("next", true, 4, Scalar::F16).unwrap();
    let left = consumer.fixed("hidden", false, 4, Scalar::F16).unwrap();
    let right = consumer.fixed("residual", false, 4, Scalar::F16).unwrap();
    let out = consumer.fixed("next", true, 4, Scalar::F16).unwrap();
    assert!(source.fixed("next", true, 4, Scalar::F32).is_err());
    for name in ["handoff-padded", "handoff-short"] {
      assert!(open(name, "mock", 0)
        .fixed("next", true, 4, Scalar::F16)
        .is_err());
    }
    let links = [(&hidden, &left), (&residual, &right)];
    assert!(consumer.run_with_fixed([]).is_err());
    assert!(consumer.run_with_fixed(links).is_err());
    input.write(&1u64.to_le_bytes()).unwrap();
    residual.write(&2u64.to_le_bytes()).unwrap();
    source.run().unwrap();
    assert!(consumer.run_with_fixed([links[0]; 2]).is_err());
    assert!(consumer.run_with_fixed([(&hidden, &input)]).is_err());
    for other in [
      open("handoff-wrong-core", "mock", 2),
      open("handoff-other", "mock-other", 0),
    ] {
      other.run().unwrap();
      let foreign = other.fixed("next", true, 4, Scalar::F16).unwrap();
      assert!(consumer.run_with_fixed([(&foreign, &left)]).is_err());
    }
    consumer.run_with_fixed(links).unwrap();
    assert_eq!(out.snapshot().unwrap(), 5u64.to_le_bytes());
    assert!(consumer.run_with_fixed([(&out, &left)]).is_err());
    input.write(&97u64.to_le_bytes()).unwrap();
    source.run().unwrap();
    assert!(consumer.run_with_fixed(links).is_err());
    assert!(out.snapshot().is_err());
    consumer.run().unwrap();
    assert_eq!(out.snapshot().unwrap(), [0; 8]);
    consumer.close().unwrap();
    source.close().unwrap();
    assert_eq!(CONTEXTS.load(Ordering::Relaxed), 0);
    assert_eq!(BUFFERS.load(Ordering::Relaxed), 0);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn qwen_fixed_packages_reset_rotate_snapshot_and_release() {
    let _guard = FIXTURE.lock().unwrap();
    let root = std::env::temp_dir().join(format!("specferry-qwen-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    for name in ["head", "embed", "decoder"] {
      package(&root, name, 128);
    }
    for i in 0..8 {
      package(&root, &format!("embed-{i}"), 128);
      if i < 6 {
        package(&root, &format!("stage{i}"), 128);
      }
    }
    let table = File::create(root.join("embedding.bin")).unwrap();
    table.set_len(248320 * 2048).unwrap();
    for id in [129u16, 130, 131, 132] {
      table
        .write_all_at(&id.to_le_bytes(), id as u64 * 2048)
        .unwrap();
    }
    drop(table);
    let generate_case = |name: &str, flags: &str, prompt: &str| {
      fs::write(root.join("ids"), prompt).unwrap();
      let mut args: Vec<OsString> = vec![
        "mock".into(),
        root.clone().into(),
        "mock".into(),
        root.join("head").into(),
        root.join("ids").into(),
        "3".into(),
        root.join(name).into(),
      ];
      for flag in flags.split_ascii_whitespace() {
        args.push(if flag == "shards" {
          root.clone().into()
        } else {
          flag.into()
        });
      }
      let result = generate(&args);
      assert_eq!(CONTEXTS.load(Ordering::Relaxed), 0);
      assert_eq!(BUFFERS.load(Ordering::Relaxed), 0);
      result
    };

    generate_case("legacy", "--profile", "129 130").unwrap();
    let legacy = fs::read_to_string(root.join("legacy/generation.json")).unwrap();
    assert!(legacy.contains(r#""tokens":[131, 132, 133]"#));
    assert!(legacy.contains(r#""decoder":{"calls":12,"#));
    assert!(legacy.contains(r#""consumed":4,"#));
    assert_eq!(RANGES.load(Ordering::Relaxed), 0);
    assert_eq!(BORROWS.load(Ordering::Relaxed), 0);

    generate_case(
      "packed",
      "--packed --single-row --direct-head --repeats 2 --independent-prompts",
      "129 130\n131",
    )
    .unwrap();
    assert_eq!(RANGES.load(Ordering::Relaxed), 14);
    assert_eq!(BORROWS.load(Ordering::Relaxed), 12);
    for (name, size, first_word) in [
      ("logits.bin", 248320 * 2, 132),
      ("hidden.bin", 1024 * 2, 132),
      ("keys.bin", 2 * 128 * 256 * 2, 4),
      ("values.bin", 2 * 128 * 256 * 2, 4),
      ("recurrent.bin", 16 * 128 * 128 * 4, 4),
    ] {
      let expected = fs::read(root.join("legacy").join(name)).unwrap();
      assert_eq!(expected.len(), size);
      assert_eq!(u16::from_le_bytes([expected[0], expected[1]]), first_word);
      assert!(fs::read(root.join("packed/run-0-0").join(name)).unwrap() == expected);
      assert!(root.join("packed/run-0-1").join(name).is_file());
      assert!(!root.join("packed/run-1-0").join(name).exists());
    }
    assert!(root.join("packed/run-1-1/generation.json").is_file());
    assert!(generate_case("packed", "--packed", "129").is_err());
    assert!(generate_case("invalid", "", "248320").is_err());
    assert!(generate_case("invalid", "", "129\n130").is_err());
    assert!(generate_case("invalid", "--independent-prompts", &"1\n".repeat(65)).is_err());
    assert!(generate_case("invalid", "", &"1 ".repeat(129)).is_err());
    assert!(!root.join("invalid").exists());
    generate_case("full", "--packed", &"129 ".repeat(128)).unwrap();
    let full = fs::read_to_string(root.join("full/generation.json")).unwrap();
    assert!(full.contains(r#""tokens":[130]"#));
    assert!(full.contains(r#""stop_reason":"capacity""#));

    fs::write(root.join("decoder/model.rknn"), "512").unwrap();
    generate_case("chat", "shards --packed --capacity 512 --chat", "31117").unwrap();
    let chat = fs::read_to_string(root.join("chat/generation.json")).unwrap();
    assert!(chat.contains(r#""tokens":[248046]"#));
    assert!(chat.contains(r#""stop_reason":"eos""#));
    assert!(chat.contains(r#""decode_tokens_per_second":null"#));
    assert!(generate_case("direct", "--packed --capacity 512 --direct-head", "1").is_err());
    for cap in [1024, 2048] {
      fs::write(root.join("decoder/model.rknn"), cap.to_string()).unwrap();
      let flags = format!("shards --packed --capacity {cap}");
      generate_case(&cap.to_string(), &flags, "31118").unwrap();
      let path = root.join(cap.to_string());
      assert_eq!(path.join("keys.bin").metadata().unwrap().len(), cap * 1024);
      let eos = fs::read_to_string(path.join("generation.json")).unwrap();
      assert!(eos.contains(r#""tokens":[248044]"#));
      assert!(eos.contains(r#""stop_reason":"eos""#));
    }
    // Sparse weight metadata alone must fail the combined packed budget,
    // before creating any model contexts or starting an output directory.
    File::create(root.join("decoder/model.weight"))
      .unwrap()
      .set_len(1 << 30)
      .unwrap();
    assert!(generate_case("over", "--packed --capacity 2048", "1").is_err());
    assert!(!root.join("over").exists());
    fs::remove_dir_all(root).unwrap();
  }
}
