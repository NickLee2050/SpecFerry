//! Pinned NP101 board watchdog. Keep the physical mapping private, enforce
//! device identity and preserve a read-only root after any ambiguous enable.
use super::check_message;
use crate::np101::health;
use specferry_inference::Result;
use std::{
  fs::{self, File, OpenOptions},
  io,
  os::fd::AsRawFd,
  os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
  path::Path,
  time::Duration,
};

const BASE: libc::off_t = 0x10046000;
const SPAN: usize = 4096;
const CR: usize = 0;
const TORR: usize = 1;
const STATUS: usize = 4;
const PARAM: usize = 0xf4 / 4;
const VERSION: usize = 0xf8 / 4;
const KIND: usize = 0xfc / 4;
const RESET_PULSE: u32 = 7 << 2;
const ENABLE: u32 = 1;

fn platform() -> Result<()> {
  let dt = Path::new("/sys/firmware/devicetree/base");
  let reg = [(BASE as u64).to_be_bytes(), (SPAN as u64).to_be_bytes()].concat();
  let ranges = fs::read_to_string("/proc/iomem")?;
  if fs::read(dt.join("model"))? != b"NP101\0"
    || fs::read(dt.join("soc/wdt/compatible"))? != b"ljm,wdt\0"
    || fs::read(dt.join("soc/wdt/status"))? != b"okay\0"
    || fs::read(dt.join("soc/wdt/reg"))? != reg
    || ranges
      .lines()
      .filter(|s| *s == "10046000-10046fff : 10046000.wdt wdt")
      .count()
      != 1
    || unsafe { libc::sysconf(libc::_SC_PAGESIZE) } != SPAN as libc::c_long
  {
    return Err("unexpected NP101 watchdog platform".into());
  }
  Ok(())
}

struct Mapping(*mut u32);
impl Drop for Mapping {
  fn drop(&mut self) {
    if unsafe { libc::munmap(self.0.cast(), SPAN) } != 0 {
      eprintln!("watchdog unmap: {}", io::Error::last_os_error());
    }
  }
}
impl Mapping {
  fn open(writable: bool) -> Result<Self> {
    platform()?;
    let memory = OpenOptions::new()
      .read(true)
      .write(writable)
      .custom_flags(libc::O_SYNC | libc::O_NOFOLLOW)
      .open("/dev/mem")?;
    let m = memory.metadata()?;
    if !m.file_type().is_char_device() || m.rdev() != libc::makedev(1, 1) {
      return Err("cannot verify physical memory device".into());
    }
    let access = if writable {
      libc::PROT_READ | libc::PROT_WRITE
    } else {
      libc::PROT_READ
    };
    let address = unsafe {
      libc::mmap(
        std::ptr::null_mut(),
        SPAN,
        access,
        libc::MAP_SHARED,
        memory.as_raw_fd(),
        BASE,
      )
    };
    if address == libc::MAP_FAILED {
      return Err(io::Error::last_os_error().into());
    }
    let regs = Self(address.cast());
    regs.idle()?;
    Ok(regs)
  }

  fn get(&self, offset: usize) -> u32 {
    // Every private offset is a naturally aligned register in this single MMIO page.
    unsafe { self.0.add(offset).read_volatile() }
  }

  fn set(&mut self, offset: usize, value: u32) {
    // DesignWare completion before readback is required even for stores to different registers.
    unsafe {
      core::arch::asm!("fence iorw,iorw", options(nostack));
      self.0.add(offset).write_volatile(value);
      core::arch::asm!("fence iorw,iorw", options(nostack));
    }
  }

  fn idle(&self) -> Result<()> {
    if self.get(KIND) != 0x44570120
      || self.get(VERSION) != 0x3131312a
      || self.get(PARAM) != 0x100002c2
      || self.get(CR) != 2
      || self.get(STATUS) != 0
      || self.get(TORR) > 15
    {
      return Err("unrecognized or active watchdog".into());
    }
    Ok(())
  }

  fn arm(&mut self, log: &mut File, attempted: &mut bool) -> Result<()> {
    self.idle()?;
    let previous = self.get(TORR);
    self.set(TORR, 0);
    if self.get(TORR) != 0 {
      self.set(TORR, previous);
      return Err("watchdog interval readback failed".into());
    }
    self.set(CR, RESET_PULSE);
    let clear = quiet(log);
    if clear.is_err() || self.get(CR) != RESET_PULSE || self.get(STATUS) != 0 {
      if self.get(CR) & ENABLE == 0 {
        self.set(CR, 2);
        self.set(TORR, previous);
      }
      if let Err(error) = clear {
        *attempted = true; // A kernel incident also forbids remounting writable.
        return Err(error);
      }
      return Err("watchdog mode readback failed".into());
    }
    *attempted = true;
    self.set(CR, RESET_PULSE | ENABLE);
    eprintln!("CR after enable=0x{:08x}", self.get(CR));
    std::thread::sleep(Duration::from_secs(6));
    Err("watchdog reboot unconfirmed, leaving root read-only".into())
  }
}

fn quiet(log: &mut File) -> Result<()> {
  if !health::drain(log, &mut [0; 4096], 256, check_message)? {
    return Err("kernel backlog during watchdog operation".into());
  }
  Ok(())
}

fn readonly(root: &File) -> Result<bool> {
  let mut state = std::mem::MaybeUninit::uninit();
  if unsafe { libc::fstatvfs(root.as_raw_fd(), state.as_mut_ptr()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  Ok(unsafe { state.assume_init() }.f_flag & libc::ST_RDONLY != 0)
}

fn remount(read_only: bool) -> Result<()> {
  let flags = libc::MS_REMOUNT | libc::MS_RELATIME | if read_only { libc::MS_RDONLY } else { 0 };
  let null = std::ptr::null();
  if unsafe { libc::mount(null, c"/".as_ptr(), null, flags, null.cast()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  Ok(())
}

pub(super) fn verify_or_reset(mut log: File, reset: bool) -> Result<()> {
  let mut regs = Mapping::open(reset)?;
  quiet(&mut log)?;
  if !reset {
    return Ok(());
  }
  let root = File::open("/")?;
  if readonly(&root)? {
    return Err("root filesystem already read-only".into());
  }
  unsafe {
    libc::sync();
  }
  if unsafe { libc::syncfs(root.as_raw_fd()) } != 0 {
    return Err(io::Error::last_os_error().into());
  }
  quiet(&mut log)?;
  remount(true)?;
  if !readonly(&root)? {
    return Err("root read-only remount not verified".into());
  }
  quiet(&mut log)?;
  eprintln!(
    "root synced and read-only, previous TORR={}",
    regs.get(TORR)
  );
  let mut attempted = false;
  let result = regs.arm(&mut log, &mut attempted);
  if !attempted && regs.get(CR) & ENABLE == 0 {
    quiet(&mut log)?;
    remount(false)?;
  }
  result
}
