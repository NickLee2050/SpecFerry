use super::Result;
use std::ops::Deref;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum DataType {
  Float16,
  Float32,
  Int32,
  Bool8,
}

pub fn parse_dtype(name: &str) -> Result<DataType> {
  match name {
    "F16" => Ok(DataType::Float16),
    "F32" => Ok(DataType::Float32),
    "I32" => Ok(DataType::Int32),
    "BOOL" => Ok(DataType::Bool8),
    _ => Err(format!("unsupported dtype: {name}").into()),
  }
}

pub fn dtype_name(dtype: DataType) -> &'static str {
  match dtype {
    DataType::Float16 => "F16",
    DataType::Float32 => "F32",
    DataType::Int32 => "I32",
    DataType::Bool8 => "BOOL",
  }
}

pub fn dtype_bytes(dtype: DataType) -> usize {
  match dtype {
    DataType::Float16 => 2,
    DataType::Float32 | DataType::Int32 => 4,
    DataType::Bool8 => 1,
  }
}

/// SDK dimensions run from the contiguous axis to the outermost axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Shape {
  axes: [usize; 8],
  rank: u8,
}

impl Shape {
  fn new(dims: &[usize]) -> Self {
    let mut axes = [0; 8];
    // Rank zero is invalid. Untrusted excessive ranks must fail validation
    // before any SDK call, just like an empty shape.
    let rank = if dims.len() > axes.len() {
      0
    } else {
      dims.len()
    };
    axes[..rank].copy_from_slice(&dims[..rank]);
    Self {
      axes,
      rank: rank as u8,
    }
  }

  pub fn as_slice(&self) -> &[usize] {
    &self.axes[..self.rank as usize]
  }
}

impl Deref for Shape {
  type Target = [usize];

  fn deref(&self) -> &[usize] {
    self.as_slice()
  }
}

impl AsRef<[usize]> for Shape {
  fn as_ref(&self) -> &[usize] {
    self
  }
}

impl<const N: usize> PartialEq<[usize; N]> for Shape {
  fn eq(&self, other: &[usize; N]) -> bool {
    self.as_slice() == other
  }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct TensorSpec {
  pub dtype: DataType,
  pub shape: Shape,
}

impl TensorSpec {
  pub fn from_port(port: &specferry_inference::artifacts::Port) -> Result<Self> {
    use specferry_inference::artifacts::Dtype;
    let dtype = match port.dtype {
      Dtype::F16 => DataType::Float16,
      Dtype::F32 => DataType::Float32,
      Dtype::I32 => DataType::Int32,
    };
    let spec = Self::new(dtype, &port.shape);
    spec.bytes()?;
    Ok(spec)
  }

  pub fn new(dtype: DataType, shape: impl AsRef<[usize]>) -> Self {
    Self {
      dtype,
      shape: Shape::new(shape.as_ref()),
    }
  }

  pub fn elements(self) -> Result<usize> {
    if self.shape.is_empty() {
      return Err("tensor rank must be in 1..=8".into());
    }
    self.shape.iter().try_fold(1usize, |count, &axis| {
      if axis == 0 || axis > u32::MAX as usize {
        return Err("tensor dimension outside the positive uint32 range".into());
      }
      count
        .checked_mul(axis)
        .ok_or_else(|| "tensor size overflow".into())
    })
  }

  pub fn bytes(self) -> Result<usize> {
    self
      .elements()?
      .checked_mul(dtype_bytes(self.dtype))
      .ok_or_else(|| "tensor byte count overflow".into())
  }
}

pub fn parse_shape(text: &str) -> Result<Shape> {
  let mut dims = Vec::with_capacity(8);
  for field in text.split(',') {
    if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) || dims.len() == 8 {
      return Err("invalid tensor dimensions".into());
    }
    dims.push(field.parse::<u32>()? as usize);
  }
  let spec = TensorSpec::new(DataType::Bool8, dims);
  spec.elements()?;
  Ok(spec.shape)
}

pub fn validate_cache_append(
  column: TensorSpec,
  index: TensorSpec,
  storage: TensorSpec,
) -> Result<()> {
  if column.dtype != DataType::Float16
    || storage.dtype != column.dtype
    || column.shape.len() != 2
    || column.shape[1] != 1
    || storage.shape.len() != 2
    || storage.shape[0] != column.shape[0]
    || index != TensorSpec::new(DataType::Int32, [1])
  {
    return Err("indexed append requires FP16 [width,1] to [width,slots] and I32[1]".into());
  }
  column.bytes()?;
  storage.bytes()?;
  Ok(())
}

fn width(heads: usize, dimension: usize) -> Result<usize> {
  heads
    .checked_mul(dimension)
    .filter(|&n| n != 0 && n <= u32::MAX as usize)
    .ok_or_else(|| "component dimension is zero or overflows".into())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvSpec {
  pub heads: usize,
  pub head_dim: usize,
  pub capacity: usize,
}

impl KvSpec {
  pub fn validate(self) -> Result<()> {
    width(self.heads, self.head_dim)?;
    if !(1..=2048).contains(&self.capacity) {
      return Err("KV capacity must be in 1..=2048".into());
    }
    self.tensor().bytes()?;
    Ok(())
  }

  pub fn tensor(self) -> TensorSpec {
    TensorSpec::new(
      DataType::Float16,
      [self.head_dim, self.capacity, self.heads],
    )
  }

  pub fn slot(self) -> TensorSpec {
    TensorSpec::new(DataType::Float16, [self.head_dim, 1, self.heads])
  }

  pub fn token_bytes(self) -> Result<usize> {
    self
      .slot()
      .bytes()?
      .checked_mul(2)
      .ok_or_else(|| "KV slot size overflow".into())
  }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaSpec {
  pub hidden: usize,
  pub heads: usize,
  pub key_dim: usize,
  pub value_dim: usize,
  pub convolution_width: usize,
  pub epsilon: f32,
}

impl DeltaSpec {
  pub fn validate(self) -> Result<()> {
    if self.hidden == 0
      || self.convolution_width < 2
      || !self.epsilon.is_finite()
      || self.epsilon <= 0.0
    {
      return Err("invalid DeltaNet dimensions or epsilon".into());
    }
    self.recurrent().bytes()?;
    self.convolution()?.bytes()?;
    Ok(())
  }

  pub fn key_width(self) -> Result<usize> {
    width(self.heads, self.key_dim)
  }

  pub fn value_width(self) -> Result<usize> {
    width(self.heads, self.value_dim)
  }

  pub fn channels(self) -> Result<usize> {
    let keys = width(2, self.key_width()?)?;
    let value = self.value_width()?;
    if value > u32::MAX as usize - keys {
      return Err("DeltaNet channel count overflows".into());
    }
    Ok(keys + value)
  }

  pub fn recurrent(self) -> TensorSpec {
    TensorSpec::new(
      DataType::Float32,
      [self.value_dim, self.key_dim, self.heads],
    )
  }

  pub fn convolution(self) -> Result<TensorSpec> {
    Ok(TensorSpec::new(
      DataType::Float16,
      [self.convolution_width, self.channels()?],
    ))
  }
}
