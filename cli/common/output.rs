use super::Options;
use serde_json::{json, Value};
use std::io::{self, Write};

pub struct Report {
  pub summary: Value,
  pub rows: Vec<Value>,
  pub errors: Vec<String>,
  pub warnings: Vec<String>,
  columns: Vec<String>,
  optional: Vec<String>,
  /// Optional groups for a named object. Machine output always uses the regular schema.
  pub(crate) details: &'static [&'static [&'static str]],
}

fn field(value: &Value) -> String {
  match value {
    Value::Null => "?".into(),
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
    Value::Array(items) if items.is_empty() => "-".into(),
    Value::Array(items) if items.iter().all(|v| v.is_string() || v.is_number()) => {
      items.iter().map(field).collect::<Vec<_>>().join(",")
    }
    _ => value.to_string(),
  }
}

impl Report {
  /// Selectable even if every row lacks a value or the query matched nothing.
  pub(crate) fn optional_fields(&mut self, names: &[&str]) {
    self.optional.extend(names.iter().map(|s| s.to_string()));
  }

  pub(crate) fn extend_columns(&mut self, columns: &[&'static str]) {
    for &column in columns {
      if !self.columns.iter().any(|s| s == column) {
        self.columns.push(column.to_string());
      }
    }
  }

  /// Heterogeneous evidence tables can omit fields absent from every record.
  /// Select columns before applying a display limit and keep empty TSV cells.
  pub(crate) fn omit_absent_columns(&mut self) {
    self.columns.retain(|name| {
      if self.rows.iter().any(|row| !row[name].is_null()) {
        true
      } else {
        self.optional.push(name.clone());
        false
      }
    });
  }

  pub(crate) fn select(mut self, fields: &[String]) -> super::Query<Self> {
    if fields.is_empty() {
      return Ok(self);
    }
    let mut available = self
      .columns
      .iter()
      .chain(&self.optional)
      .collect::<std::collections::BTreeSet<_>>();
    for row in self.rows.iter().filter_map(Value::as_object) {
      available.extend(row.keys());
    }
    for (i, name) in fields.iter().enumerate() {
      if !available.contains(name) || fields[..i].contains(name) {
        let names = available
          .into_iter()
          .map(String::as_str)
          .collect::<Vec<_>>();
        return Err(format!(
          "Unknown or repeated field '{name}'. Available: {}",
          names.join(", ")
        ));
      }
    }
    self.columns = fields.to_vec();
    self.details = &[];
    for row in self.rows.iter_mut().filter_map(Value::as_object_mut) {
      row.retain(|name, _| fields.contains(name));
      for name in fields {
        row.entry(name).or_insert(Value::Null);
      }
    }
    Ok(self)
  }

  fn visible(&self, opts: &Options) -> &[Value] {
    let default = if opts.compact { 10 } else { self.rows.len() };
    &self.rows[..self.rows.len().min(opts.limit.map_or(default, |n| n.get()))]
  }

  pub fn markdown(&self, opts: &Options, mut out: impl Write) -> io::Result<()> {
    let line = |cells: Vec<String>| format!("| {} |", cells.join(" | "));
    let rows = self.visible(opts);
    writeln!(
      out,
      "`rows={} omitted={} errors={} warnings={}`\n",
      rows.len(),
      self.rows.len() - rows.len(),
      self.errors.len(),
      self.warnings.len()
    )?;
    if self.summary != json!({}) {
      writeln!(
        out,
        "`{}`\n",
        self.summary.to_string().replace('`', "\\u0060")
      )?;
    }
    if self.columns.is_empty() || rows.is_empty() {
      return Ok(());
    }
    writeln!(
      out,
      "{}",
      line(self.columns.iter().map(|s| s.to_string()).collect())
    )?;
    writeln!(out, "{}", line(vec!["---".into(); self.columns.len()]))?;
    for row in rows {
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
      columns: columns.iter().map(|&k| k.to_owned()).collect(),
      optional: vec![],
      details: &[],
    }
  }

  pub fn write(&self, opts: &Options, mut out: impl Write) -> io::Result<()> {
    let total = self.rows.len();
    let rows = self.visible(opts);
    let count = rows.len();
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
          "messages": {"warnings": self.warnings, "errors": self.errors},
          "rows": rows
        }),
      )?;
      return writeln!(out);
    }
    write!(out, "rows={count} omitted={omitted}")?;
    if incomplete || !self.warnings.is_empty() {
      write!(
        out,
        " errors={} warnings={}",
        self.errors.len(),
        self.warnings.len()
      )?;
    }
    if !opts.verbose {
      if let Some(summary) = self.summary.as_object() {
        for (key, value) in summary {
          if value.is_null()
            || key == "order"
            || (opts.compact
              && ((value == 0
                && (key.starts_with("missing_")
                  || matches!(
                    key.as_str(),
                    "duplicate_observations" | "unknown_load_requests" | "excluded_requests"
                  )))
                || matches!(key.as_str(), "started_at" | "released_at")))
            || (opts.compact
              && count > 0
              && !matches!(key.as_str(), "counts" | "queue_states")
              && (value.is_array() || value.is_object() || field(value).len() > 60))
          {
            continue;
          }
          if key != "rows" {
            write!(out, " {key}={}", field(value))?;
          }
        }
      }
    }
    writeln!(out)?;
    if opts.verbose {
      writeln!(out, "{}", self.summary)?;
      for row in rows {
        writeln!(out, "{row:#}")?;
      }
    } else if !opts.compact && count == 1 && !self.details.is_empty() {
      for group in self.details {
        let mut sep = "";
        for &k in *group {
          let value = &rows[0][k];
          if value.is_null() || value == "" || value.as_array().is_some_and(Vec::is_empty) {
            continue;
          }
          write!(out, "{sep}{k}={}", field(value))?;
          sep = "  ";
        }
        if !sep.is_empty() {
          writeln!(out)?;
        }
      }
    } else if count > 0 {
      let mut table = vec![self.columns.clone()];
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
        let line = cells.join(sep);
        writeln!(
          out,
          "{}",
          if opts.compact { &line } else { line.trim_end() }
        )?;
      }
    }
    Ok(())
  }
}
