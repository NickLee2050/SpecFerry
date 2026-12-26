use super::Options;
use serde_json::{json, Value};
use std::io::{self, Write};

pub struct Report {
  pub summary: Value,
  pub rows: Vec<Value>,
  pub errors: Vec<String>,
  pub warnings: Vec<String>,
  columns: &'static [&'static str],
}

fn field(value: &Value) -> String {
  match value {
    Value::Null => "-".into(),
    Value::Number(n) if n.is_f64() => {
      let x = n.as_f64().unwrap();
      if x != 0.0 && x.abs() < 1e-5 {
        format!("{x:.3e}")
      } else {
        format!("{x:.6}")
          .trim_end_matches('0')
          .trim_end_matches('.')
          .to_owned()
      }
    }
    Value::String(s) => s
      .chars()
      .map(|c| if c.is_control() { ' ' } else { c })
      .collect(),
    _ => value.to_string(),
  }
}

impl Report {
  pub fn markdown(&self, opts: &Options, mut out: impl Write) -> io::Result<()> {
    let line = |cells: Vec<String>| format!("| {} |", cells.join(" | "));
    if self.columns.is_empty() || self.rows.is_empty() {
      return writeln!(out, "`{}`", self.summary);
    }
    writeln!(
      out,
      "{}",
      line(self.columns.iter().map(|s| s.to_string()).collect())
    )?;
    writeln!(out, "{}", line(vec!["---".into(); self.columns.len()]))?;
    for row in self
      .rows
      .iter()
      .take(opts.limit.map_or(usize::MAX, |v| v.get()))
    {
      writeln!(
        out,
        "{}",
        line(
          self
            .columns
            .iter()
            .map(|k| field(&row[k]).replace('|', "\\|"))
            .collect()
        )
      )?;
    }
    Ok(())
  }

  pub fn new(columns: &'static [&'static str]) -> Self {
    Self {
      summary: json!({}),
      rows: vec![],
      errors: vec![],
      warnings: vec![],
      columns,
    }
  }

  pub fn write(&self, opts: &Options, mut out: impl Write) -> io::Result<()> {
    let total = self.rows.len();
    let default = if opts.compact { 10 } else { total };
    let count = total.min(opts.limit.map_or(default, |n| n.get()));
    let rows = &self.rows[..count];
    let omitted = total - count;
    let incomplete = !self.errors.is_empty();
    if opts.json {
      serde_json::to_writer(
        &mut out,
        &json!({
          "summary": self.summary,
          "total": total,
          "omitted": omitted,
          "incomplete": incomplete,
          "warnings": self.warnings.len(),
          "rows": rows
        }),
      )?;
      return writeln!(out);
    }
    writeln!(
      out,
      "{} total={total} omitted={omitted} incomplete={incomplete}",
      self.summary
    )?;
    if opts.verbose {
      for row in rows {
        writeln!(out, "{row:#}")?;
      }
    } else if count > 0 {
      let mut table = vec![self
        .columns
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>()];
      table.extend(
        rows
          .iter()
          .map(|row| self.columns.iter().map(|k| field(&row[k])).collect()),
      );
      let mut widths = vec![0; self.columns.len()];
      if !opts.compact {
        for line in &table {
          for (width, cell) in widths.iter_mut().zip(line) {
            *width = (*width).max(cell.chars().count());
          }
        }
      }
      let sep = if opts.compact { "\t" } else { "  " };
      for line in table {
        let cells = line
          .iter()
          .zip(&widths)
          .map(|(s, w)| format!("{s:w$}"))
          .collect::<Vec<_>>();
        writeln!(out, "{}", cells.join(sep).trim_end())?;
      }
    }
    Ok(())
  }
}
