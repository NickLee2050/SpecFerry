use crate::common::{Options, Platform, Query, Report};
use crate::platform::{np101, rk1828, source};
use std::path::Path;
pub fn status(location: &Path, opts: &Options) -> Query<Report> {
    let (kind, path) = source(location, opts, false)?;
    let mut report = Report::new(match kind {
        Platform::Rk1828 => &["record", "kind", "state", "time", "exit"],
        Platform::Np101 => &["record", "state", "time", "reason"],
    });
    match kind {
        Platform::Rk1828 => rk1828::queue::status(&path, &mut report)?,
        Platform::Np101 => np101::health::status(&path, &mut report)?,
    }
    Ok(report)
}
