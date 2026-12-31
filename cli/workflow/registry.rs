use super::{error, identifier};
use crate::common::{output_dir, repository, storage, Query, Report};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, path::Path};

const RETIRED: &str = ".specferry/retired.toml";

fn retired(root: &Path) -> Query<BTreeSet<String>> {
  Ok(
    strings(&read(&root.join(RETIRED))?["entries"])?
      .into_iter()
      .collect(),
  )
}

pub(crate) struct Catalog(pub Value);

pub fn read(path: &Path) -> Query<Value> {
  match fs::read_to_string(path) {
    Ok(data) => toml::from_str(&data).map_err(|e| format!("{}: {e}", path.display())),
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(json!({})),
    Err(e) => Err(format!("{}: {e}", path.display())),
  }
}

pub fn overlay(base: &mut Value, extra: &Value) {
  if let Some(table) = extra.as_object() {
    if !base.is_object() {
      *base = json!({});
    }
    for (k, v) in table {
      overlay(&mut base[k], v)
    }
  } else if !extra.is_null() {
    *base = extra.clone();
  }
}

pub fn strings(value: &Value) -> Query<Vec<String>> {
  if value.is_null() {
    return Ok(vec![]);
  }
  serde_json::from_value(value.clone()).map_err(error)
}

impl Catalog {
  pub fn load(root: &Path) -> Query<Self> {
    let mut data: Value =
      toml::from_str(include_str!("../../config/catalog.toml")).map_err(error)?;
    if repository(root) {
      let file = root.join("config/catalog.toml");
      if file.try_exists().map_err(error)? {
        let mut project = read(&file)?;
        // An older checkout can narrow availability, but cannot revive a retired model.
        let models = project
          .as_object_mut()
          .ok_or("Expected a project catalog")?
          .entry("models")
          .or_insert_with(|| json!({}))
          .as_object_mut()
          .ok_or("Invalid group models")?;
        for (name, model) in data["models"]
          .as_object()
          .ok_or("Missing built-in models")?
        {
          if model["status"] == "retired" {
            let row = models.entry(name.as_str()).or_insert_with(|| model.clone());
            if !row.is_object() {
              return Err(format!("Invalid models definition: {name}"));
            }
            row["status"] = json!("retired");
          }
        }
        data = project;
      }
      let local = read(&root.join(".specferry/catalog.toml"))?;
      for group in [
        "targets",
        "models",
        "operators",
        "programs",
        "artifacts",
        "workloads",
      ] {
        if let Some(rows) = local[group].as_object() {
          for (key, overrides) in rows {
            let original = &data[group][key];
            if original["status"] == "retired"
              && overrides.get("status").is_some()
              && overrides["status"] != "retired"
            {
              return Err(format!("Cannot reactivate retired {group} entry {key}"));
            }
            if let Some(extra) = overrides.get("retired-targets") {
              let new = strings(extra)?;
              if strings(&original["retired-targets"])?
                .iter()
                .any(|s| !new.contains(s))
              {
                return Err(format!("Cannot drop project exclusions for {key}"));
              }
            }
          }
        }
      }
      overlay(&mut data, &local);
      for entry in retired(root)? {
        let parts: Vec<_> = entry.split('/').collect();
        match parts.as_slice() {
          [group @ ("targets" | "models"), key] => {
            if data[*group][*key].is_object() {
              data[*group][*key]["status"] = json!("retired");
            }
          }
          ["models", model, target] => {
            if data["models"][*model].is_object() {
              let row = &mut data["models"][*model];
              let mut targets = strings(&row["retired-targets"])?;
              targets.push(target.to_string());
              row["retired-targets"] = json!(targets);
            }
          }
          _ => return Err(format!("Invalid retirement entry: {entry}")),
        }
      }
    }
    let db = Self(data);
    for group in [
      "targets",
      "models",
      "operators",
      "programs",
      "artifacts",
      "workloads",
    ] {
      for (key, row) in db.entries(group)? {
        identifier(key)?;
        if !row.is_object()
          || !matches!(
            row["status"].as_str().unwrap_or("active"),
            "active" | "retired" | "deprecated" | "experimental"
          )
          || row.get("status").is_some_and(|v| !v.is_string())
        {
          return Err(format!("Invalid {group} definition: {key}"));
        }
        for alias in strings(&row["aliases"])? {
          identifier(&alias)?;
        }
        // Saved jobs use exact keys, while new requests also match aliases and case variants.
        if group == "models" && row["status"] == "retired" {
          db.resolve(group, key)?;
        }
        strings(&row["retired-targets"])?;
      }
    }
    Ok(db)
  }
  /// Site retirements only restrict the catalog. Restoring never overrides a project exclusion.
  pub fn lifecycle(
    &self,
    root: &Path,
    model: Option<&str>,
    targets: &[String],
    retire: bool,
    preview: bool,
  ) -> Query<Report> {
    if !repository(root) {
      return Err("Select a checkout".into());
    }
    let keys: Vec<String> = if let Some(name) = model {
      let id = self.resolve("models", name)?;
      if targets.is_empty() {
        vec![format!("models/{id}")]
      } else {
        targets.iter().map(|t| format!("models/{id}/{t}")).collect()
      }
    } else if !targets.is_empty() {
      targets.iter().map(|t| format!("targets/{t}")).collect()
    } else {
      return Err("Select targets explicitly".into());
    };
    let _guard = if preview {
      None
    } else {
      output_dir(root, Path::new(".specferry")).map_err(error)?;
      Some(storage::lock(&root.join(".specferry/retired.lock"), true).map_err(error)?)
    };
    let mut entries = retired(root)?;
    let mut report = Report::new(&["entry", "locally_retired", "changed"]);
    let mut save = false;
    for key in keys {
      let changed = if retire {
        entries.insert(key.clone())
      } else {
        entries.remove(&key)
      };
      save |= changed;
      report
        .rows
        .push(json!({"entry":key,"locally_retired":retire,"changed":changed}));
    }
    if save && !preview {
      let data = format!("entries = {}\n", json!(entries));
      storage::atomic(&root.join(RETIRED), data.as_bytes()).map_err(error)?;
    }
    report.summary = json!({"preview":preview,"updated":save && !preview,"scope":"local only"});
    Ok(report)
  }
  pub fn entries(&self, group: &str) -> Query<Vec<(&str, &Value)>> {
    if self.0.get(group).is_none() {
      return Ok(vec![]);
    }
    Ok(
      self.0[group]
        .as_object()
        .ok_or_else(|| format!("Invalid group {group}"))?
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect(),
    )
  }
  pub fn resolve(&self, group: &str, name: &str) -> Query<String> {
    self
      .lookup(group, name)?
      .ok_or_else(|| format!("Unknown {group} entry: {name}"))
  }
  pub fn lookup(&self, group: &str, name: &str) -> Query<Option<String>> {
    identifier(name)?;
    let mut names = Vec::new();
    for (key, row) in self.entries(group)? {
      if key.eq_ignore_ascii_case(name)
        || strings(&row["aliases"])?
          .iter()
          .any(|s| s.eq_ignore_ascii_case(name))
      {
        names.push(key);
      }
    }
    match names.as_slice() {
      [key] => Ok(Some(key.to_string())),
      [] => Ok(None),
      _ => Err(format!("Ambiguous {name}: {}", names.join(", "))),
    }
  }
  pub fn targets(&self, values: &[String]) -> Query<Vec<String>> {
    let mut out = vec![];
    for val in values {
      let key = self.resolve("targets", val)?;
      if !out.contains(&key) {
        out.push(key)
      }
    }
    Ok(out)
  }
  pub fn check(&self, kind: &str, name: &str, target: &str) -> Query<()> {
    for (group, key) in [(kind, name), ("targets", target)] {
      let row = &self.0[group][key];
      if row.is_null()
        || row["status"] == "retired"
        || strings(&row["retired-targets"])?
          .iter()
          .any(|v| v == target || self.0["targets"][target]["adapter"] == *v)
      {
        return Err(format!(
          "Unavailable or retired {group} entry: {key} on {target}"
        ));
      }
    }
    Ok(())
  }
  pub fn list(&self, group: &str, name: Option<&str>, targets: &[String]) -> Query<Report> {
    let key = name.map(|s| self.resolve(group, s)).transpose()?;
    let mut r = Report::new(match (group, targets.is_empty()) {
      ("models", true) => &[
        "name",
        "status",
        "family",
        "variant",
        "layers",
        "components",
        "retired-targets",
      ],
      ("models", false) => &[
        "name",
        "target",
        "status",
        "family",
        "variant",
        "layers",
        "components",
      ],
      ("workloads", true) => &["name", "status", "tokens", "requests", "description"],
      ("workloads", false) => &[
        "name",
        "target",
        "status",
        "tokens",
        "requests",
        "description",
      ],
      (_, true) => &["name", "status", "description"],
      (_, false) => &["name", "target", "status", "description"],
    });
    r.summary = json!({"catalog":group});
    for (k, v) in self.entries(group)? {
      if key.as_ref().is_some_and(|s| s != k) {
        continue;
      }
      let mut row = v.clone();
      row["name"] = json!(k);
      if row["status"].is_null() {
        row["status"] = json!("active")
      }
      if !targets.is_empty() {
        for t in targets {
          if row["target"].is_string() && row["target"] != *t {
            continue;
          }
          let mut item = row.clone();
          item["target"] = json!(t);
          if self.check(group, k, t).is_err() {
            item["status"] = json!("retired")
          }
          r.rows.push(item);
        }
      } else {
        r.rows.push(row)
      }
    }
    Ok(r)
  }
}
