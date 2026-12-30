//! Shared generation contracts plus the RKNN3 package loader.
pub mod package;
pub use specferry_inference::*;

use requests::channel::Channel;
use std::io;
use std::os::{fd::AsFd, unix::net::UnixStream};
use std::time::{Duration, Instant};

/// Both RK1828 runners inherit one private socket and reserve time for shutdown.
pub fn supervised_channel() -> Result<(Channel, Instant)> {
  let socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
  socket.peer_addr()?;
  let seconds = std::env::var("SPECFERRY_RUN_SECONDS")?.parse::<u64>()?;
  if !(16..=900).contains(&seconds) {
    return Err("Missing supervisor time budget".into());
  }
  Ok((
    Channel::new(socket),
    Instant::now() + Duration::from_secs(seconds - 10),
  ))
}
