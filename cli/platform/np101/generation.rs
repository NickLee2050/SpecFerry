use super::read;
use crate::common::{child, Query, Report};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn duration(data: &Value, key: &str) -> Query<f64> {
    data[key]
        .as_f64()
        .filter(|n| *n >= 0.0)
        .ok_or_else(|| format!("Missing or invalid {key}"))
}

fn measurement(path: &Path, mode: &str, setup: &Value) -> Query<Value> {
    let data = read(path)?;
    if data.get("tokens").is_some_and(|v| !v.is_array())
        || data.get("token_seconds").is_some_and(|v| !v.is_array())
        || data.get("generated_tokens").is_some_and(|v| !v.is_u64())
    {
        return Err("Invalid generation field type".into());
    }
    let ids = data["tokens"].as_array().map(|v| v.len() as u64);
    let n = data["generated_tokens"]
        .as_u64()
        .or(ids)
        .ok_or("Missing token count")?;
    let first = duration(&data, "first_token_seconds")?;
    let wall = duration(&data, "total_seconds")?;
    if n == 0
        || ids.is_some_and(|count| count != n)
        || wall <= 0.0
        || wall < first
        || (n > 1 && wall == first)
    {
        return Err("Inconsistent token count or timing".into());
    }
    if let Some(times) = data["token_seconds"].as_array() {
        if times.len() as u64 != n - 1
            || times.iter().any(|v| !v.as_f64().is_some_and(|x| x > 0.0))
            || first + times.iter().filter_map(Value::as_f64).sum::<f64>() > wall + 1e-6
        {
            return Err("Invalid per-token intervals".into());
        }
    }
    if data.get("prefill_seconds").is_some() && duration(&data, "prefill_seconds")? > first {
        return Err("Prefill exceeds TTFT".into());
    }
    let decode = (n > 1).then(|| (n - 1) as f64 / (wall - first));
    let output = n as f64 / wall;
    if !output.is_finite() || decode.is_some_and(|d| !d.is_finite()) {
        return Err("Invalid throughput".into());
    }
    // Consumed positions may include retained history. Do not infer prompt length from them.
    if let Some(cap) = data.get("max_new_tokens") {
        if !cap
            .as_u64()
            .is_some_and(|v| v >= n && (data["stop_reason"] != "max_new_tokens" || n == v))
        {
            return Err("Inconsistent output limit".into());
        }
    }
    Ok(json!({
        "platform": "np101", "backend": mode, "source": path,
        "scope": data["scope"].as_str().unwrap_or("single"), "runs": 1,
        "timing": data["timing"].as_str().unwrap_or("generation"),
        "model": data["model"], "input": data["input_tokens"], "cap": data["max_new_tokens"],
        "capacity": data.get("capacity").unwrap_or(&setup["capacity"]), "decoder": data["decoder"],
        "request_id": data["request_id"], "output": n, "stop": data["stop_reason"],
        "ttft_s": first, "wall_s": wall, "output_tok_s": output, "decode_tok_s": decode,
        "prefill_s": data["prefill_seconds"], "prepare_s": setup["initialize_seconds"],
        "state_preparation_s": data["state_preparation_seconds"]
    }))
}

fn files(base: &Path) -> Query<Vec<PathBuf>> {
    let mut paths = vec![];
    for entry in base.read_dir().map_err(|e| e.to_string())? {
        let name = entry.map_err(|e| e.to_string())?.file_name();
        let name = name.to_string_lossy();
        if name
            .strip_prefix("measured.")
            .and_then(|s| s.strip_suffix(".json"))
            .is_some_and(|n| n.parse::<u32>().is_ok())
        {
            paths.push(child(base, &name)?);
        }
    }
    paths.sort();
    Ok(paths)
}

pub fn load(path: &Path, report: &mut Report) -> Query<()> {
    let explicit = path.is_file();
    let run = if explicit {
        path.parent().unwrap()
    } else {
        path
    };
    let mut groups = vec![];
    if !explicit || path.ends_with("result.json") {
        for (dir, mode) in [
            ("board/native", "soc"),
            ("native", "soc"),
            ("device", "ep"),
            (".", "unknown"),
        ] {
            let dir = run.join(dir);
            if !dir.is_dir() {
                continue;
            }
            let dir = dir.canonicalize().map_err(|e| e.to_string())?;
            if !dir.starts_with(run) {
                return Err("Measurement directory escapes selected run".into());
            }
            let records = files(&dir)?;
            if !records.is_empty() {
                groups.push((dir, mode, records));
            }
        }
    }
    let (base, mut mode, records) = match groups.len() {
        0 if explicit && !path.ends_with("result.json") => {
            (run.to_owned(), "unknown", vec![path.to_owned()])
        }
        0 if explicit || run.join("result.json").is_file() => {
            let source = child(run, "result.json")?;
            let j = read(&source)?;
            if j.get("first_token_seconds").is_some() {
                (run.to_owned(), "unknown", vec![source])
            } else {
                let p = &j["performance"];
                let count = p["requests"]
                    .as_u64()
                    .filter(|n| *n > 0)
                    .ok_or("No generation measurements in result.json")?;
                let decode = if p["decode_tokens_per_second"].is_null() {
                    None
                } else {
                    Some(duration(p, "decode_tokens_per_second")?)
                };
                let output = p["generated_tokens"]
                    .as_u64()
                    .ok_or("Missing summary token count")?;
                report.rows.push(json!({
                    "platform":"np101", "scope":"summary", "backend":"unknown", "source":source,
                    "runs":count, "output":output, "ttft_s":duration(p,"first_token_seconds")?,
                    "output_tok_s":duration(p,"output_tokens_per_second")?, "decode_tok_s":decode
                }));
                return Ok(());
            }
        }
        0 => return Err("No measured.*.json files. Select a native or device run.".into()),
        1 => groups.remove(0),
        _ => {
            return Err(format!(
                "Multiple measurement groups. Select --location: {}",
                groups
                    .iter()
                    .map(|x| x.0.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
    };
    if base.ends_with("device") {
        mode = "ep";
    }
    if base.ends_with("board/native") {
        mode = "soc";
    }
    if base.join("platform.json").exists() {
        let platform = read(&child(&base, "platform.json")?)?;
        mode = match platform["target"].as_str() {
            Some("soc") => "soc",
            Some("ep") => "ep",
            _ => mode,
        };
    }
    let setup = if base.join("initialization.json").exists() {
        read(&child(&base, "initialization.json")?)?
    } else {
        Value::Null
    };
    for record in records {
        match measurement(&record, mode, &setup) {
            Ok(row) => report.rows.push(row),
            Err(e) => report.errors.push(format!("{}: {e}", record.display())),
        }
    }
    Ok(())
}
