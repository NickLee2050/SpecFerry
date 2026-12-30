//! Recover the process boundary from the selected run. Never execute a recorded command.
use super::{error, read};
use crate::common::Query;
use crate::experiments::provenance::{self, route};
use serde_json::{json, Value};
use std::path::Path;

// Some deployments are shared by adjacent runs. Permit only fixed manifest file names
// under the checkout's RK1828 cache, never paths elsewhere on the host.
fn describe(root: &Path, path: &Path, info: &mut Value) {
  let base = root
    .ancestors()
    .nth(3)
    .filter(|checkout| {
      crate::common::repository(checkout)
        && root.parent() == Some(checkout.join(crate::common::RK_RUNS).as_path())
    })
    .and_then(|_| root.parent())
    .unwrap_or(root);
  let Some(text) = path
    .strip_prefix(base)
    .ok()
    .and_then(|p| p.to_str())
    .and_then(|p| read(base, p).ok())
  else {
    return;
  };
  let Some(first) = text.lines().next() else {
    return;
  };
  let Some(header) = first.split_whitespace().next() else {
    return;
  };
  let (model, capacity, precision, backend) =
    if let ["specferry-qwen4-v2", p, c] = first.split_whitespace().collect::<Vec<_>>().as_slice() {
      ("qwen4-9b-a3b", *c, *p, "specferry")
    } else {
      let Some((family, rest)) = header
        .strip_prefix("specferry-")
        .and_then(|s| s.strip_suffix("-v1"))
        .and_then(|s| s.split_once("-c"))
      else {
        return;
      };
      let model = match family {
        "qwen35-0.8b" => "qwen3.5-0.8b",
        "qwen35-9b" => "qwen3.5-9b",
        "gemma4-e4b" | "gemma4-12b" => family,
        _ => return,
      };
      let Some((c, recipe)) = rest.split_once('-') else {
        return;
      };
      let p = recipe
        .split('-')
        .find(|s| matches!(*s, "w4a16" | "w6a16" | "w8a16"))
        .unwrap_or("");
      let backend = if recipe.ends_with("-session") {
        "llm-session"
      } else if !p.is_empty() {
        "specferry"
      } else {
        return;
      };
      (model, c, p, backend)
    };
  let Ok(n) = capacity.parse::<u64>() else {
    return;
  };
  info["capacity"] = json!(n);
  info["model"] = json!(model);
  if !precision.is_empty() {
    info["decoder"] = json!(precision.to_ascii_lowercase());
  }
  info["compile_backend"] = json!(backend);
  info["manifest"] = json!(first);
  info["deployment"] = json!(path.parent());
}

fn invocation(root: &Path, cmd: &[String]) -> Value {
  let mut info = json!({});
  let Some(exe) = cmd
    .first()
    .and_then(|s| Path::new(s).file_name())
    .and_then(|s| s.to_str())
  else {
    return info;
  };
  let arg = |i: usize| cmd.get(i).map_or("", String::as_str);
  let mode = arg(1);
  let (backend, model, file) = match (exe, mode) {
    ("specferry_rk1828_gemma_session" | "token_gemma_session", "--local-e4b") => {
      ("llm-session", "gemma4-e4b", Some("session.tsv"))
    }
    ("specferry_rk1828_gemma_session", "--local-12b") => {
      ("llm-session", "gemma4-12b", Some("session.tsv"))
    }
    ("specferry_rk1828_qwen_segmented_session", "--local-9b") => {
      ("llm-session", "qwen3.5-9b", Some("session.tsv"))
    }
    ("specferry_rk1828_qwen_session" | "specferry_small_session", "--c2048") => {
      if arg(3).ends_with("-llm.rknn")
        && arg(4).ends_with("-llm.weight")
        && arg(5).ends_with("-llm.embed.bin")
      {
        info["capacity"] = json!(2048);
        info["compile_backend"] = json!("llm-session");
        info["deployment"] = json!(Path::new(arg(3)).parent());
      }
      ("llm-session", "qwen3.5-0.8b", None)
    }
    (
      "specferry_dense" | "delta_narrow_dense" | "specferry_rk1828_dense_generate",
      "--qwen-rows" | "--qwen-row-replay" | "--qwen-hidden-replay",
    ) => ("specferry", "", Some("rows.tsv")),
    ("specferry_rk1828_gemma_generate" | "e4b_pair", _) => {
      ("specferry", "gemma4-e4b", Some("paired.tsv"))
    }
    ("gemma", _)
      if cmd.windows(2).any(|a| {
        a[0] == "--history-policy"
          && matches!(a[1].as_str(), "joint-compare" | "isolate" | "split-compare")
      }) && arg(3).ends_with("/m128")
        && mode.ends_with("/m1")
        && arg(2) == "-" =>
    {
      ("specferry", "gemma4-e4b", Some("paired.tsv"))
    }
    ("long_q4_generate" | "specferry_rk1828_qwen4_generate", _) => {
      ("specferry", "qwen4-9b-a3b", Some("package.tsv"))
    }
    ("pair_gemma_generate", "--unified") => ("specferry", "gemma4-12b", Some("placement.tsv")),
    ("specferry_moe", "--resident-diagnostic") => ("specferry", "gemma4-14b-a4b", None),
    _ => ("unknown", "", None),
  };
  if !model.is_empty() {
    info["model"] = json!(model);
  }
  if let Some(file) = file {
    let path = match file {
      "session.tsv" => cmd
        .iter()
        .skip(2)
        .find(|v| Path::new(v).is_absolute())
        .map(|s| Path::new(s).join(file)),
      "package.tsv" => Path::new(mode)
        .ends_with(file)
        .then(|| Path::new(mode).to_owned()),
      "paired.tsv" => cmd
        .windows(2)
        .find(|v| v[0] == "--paired-placement" && Path::new(&v[1]).ends_with(file))
        .map(|v| Path::new(&v[1]).to_owned()),
      _ => Some(Path::new(arg(2)).join(file)),
    };
    if let Some(path) = path {
      describe(root, &path, &mut info);
    }
  }
  if cmd.iter().any(|s| s == "--greedy") {
    info["policy"] = json!("greedy");
  }
  info["execution_backend"] = json!(backend);
  if cmd
    .iter()
    .any(|s| matches!(s.as_str(), "--replay-block" | "--hybrid"))
    || arg(3) == "chain"
  {
    info["execution_backend"] = json!("mixed");
  }
  info["program"] = json!(exe);
  info
}

pub(super) fn metadata(dir: &Path, key: &str, file: &str) -> Query<Value> {
  case(dir, key, file, &format!("qualify/results/{key}"))
}

pub(crate) struct Guard {
  pub exit: Option<i32>,
  pub release: bool,
  pub pass: Option<String>,
  pub confirmed: bool,
}

// A per-job release by the independent controller follows the inner guard's release.
pub(crate) fn guard(root: &Path, case: &str) -> Query<Guard> {
  let marker = |name: &str| {
    let path = format!("{case}/{name}");
    root
      .join(&path)
      .is_file()
      .then(|| read(root, &path))
      .transpose()
  };
  let present = |name: &str| marker(name).map(|s| s.is_some_and(|v| !v.trim().is_empty()));
  let release = present("release")?;
  let pass = marker("pass")?.filter(|s| !s.trim().is_empty());
  let status = marker("status")?;
  let exit = status.as_ref().and_then(|s| s.trim().parse().ok());
  let independent =
    root.join("control/begin").is_file() && root.join("evidence/controller.log").is_file();
  let confirmed = release
    && pass.is_some()
    && status.is_some_and(|s| s.trim() == "0")
    && !root.join(case).join("halt").try_exists().map_err(error)?
    && (!independent || present("released")?);
  Ok(Guard {
    exit,
    release,
    pass,
    confirmed,
  })
}

pub(crate) fn command(root: &Path, case: &str) -> Query<Value> {
  let path = format!("{case}/command");
  if !root.join(&path).is_file() {
    return Ok(json!({}));
  }
  let command = shlex::split(&read(root, &path)?).unwrap_or_default();
  Ok(invocation(root, &command))
}

pub(super) fn case(dir: &Path, key: &str, file: &str, case: &str) -> Query<Value> {
  let root = dir.parent().ok_or("Missing evidence parent")?;
  let evidence = |name: &str| {
    let path = format!("{case}/{name}");
    root
      .join(&path)
      .is_file()
      .then(|| read(root, &path))
      .transpose()
  };
  let Guard {
    pass,
    confirmed: released,
    ..
  } = guard(root, case)?;
  let started = evidence("start")?;
  let mut info = command(root, case)?;
  info["job"] = json!(key);
  info["source_type"] = json!("observed");
  info["source"] = json!(file);
  info["evidence"] = json!(dir.join(file));
  info["release"] = json!(if released { "recorded" } else { "unverified" });
  info["started_at"] = json!(started.as_ref().map(|s| s.trim()));
  if released {
    info["released_at"] = json!(pass.as_ref().map(|s| s.trim()));
  }
  if released || started.is_some() || info["program"].is_string() {
    info["process_id"] = json!(root.join(case));
  }
  Ok(info)
}

pub(super) fn apply(row: &mut Value, info: &Value, hints: &Value) {
  let get = |k: &str| hints[k].as_str().unwrap_or_default();
  let step = |k: &str| {
    info[k]
      .as_str()
      .filter(|s| *s != "unknown")
      .unwrap_or_else(|| get(k))
  };
  let compile = step("compile_backend");
  let execute = step("execution_backend");
  let backend = route(
    compile,
    execute,
    &[
      get("backend"),
      get("path"),
      get("profile"),
      get("execution_backend"),
      get("compile_backend"),
      info["job"].as_str().unwrap_or_default(),
    ],
  );
  let backend = provenance::segments(backend, &[hints]);
  let object = row.as_object_mut().expect("validated record");
  object.extend(info.as_object().unwrap().clone());
  row["backend"] = json!(backend);
  row["compile_backend"] = json!(provenance::normalize(compile));
  row["execution_backend"] = json!(provenance::normalize(execute));
  row["attempt"] = json!(hints["attempt"].as_u64());
  let event = hints["load_id"].as_str().filter(|s| !s.is_empty());
  if event.is_some() || info["process_id"].is_string() {
    let process = info["process_id"]
      .as_str()
      .unwrap_or_else(|| info["evidence"].as_str().unwrap());
    let identity = match row["attempt"].as_u64() {
      Some(n) => format!("{process}@{n}"),
      None => process.to_owned(),
    };
    row["process_id"] = json!(identity);
    row["load_id"] = json!(event.map_or_else(|| identity.clone(), |id| format!("{identity}#{id}")));
  }
  if backend == "mixed" || provenance::rejected(hints) {
    row["status"] = json!("diagnostic");
  }
  row["quality"] = json!(if row["invalid"].as_str().is_some_and(|s| !s.is_empty()) {
    "invalid"
  } else {
    "unknown"
  });
  if row["wall_s"].is_number() {
    row["timing_valid"] = json!(matches!(
      row["status"].as_str(),
      Some("matched" | "measured")
    ));
  }
  provenance::stamp(row, backend, false);
}
