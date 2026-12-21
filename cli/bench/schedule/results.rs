use super::{Launch, Profile};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Error, Result};

pub(super) struct Sample {
    pub tag: String,
    pub signature: Value,
    pub count: u32,
    pub rate: f64,
    pub record: Value,
}

fn fields(text: &str) -> Result<HashMap<&str, &str>> {
    let mut map = HashMap::new();
    for (key, value) in text
        .split_ascii_whitespace()
        .filter_map(|s| s.split_once('='))
    {
        if map.insert(key, value).is_some() {
            return Err(Error::other(format!("Duplicate {key}")));
        }
    }
    Ok(map)
}

pub(super) fn validate(profile: Profile, job: &Launch, text: &str) -> Result<Vec<Sample>> {
    let session = profile == Profile::Gemma12W4;
    let marker = if session { "callbacks=" } else { "request=" };
    let separator = format!("\n{marker}");
    let mut blocks = text.split(&separator);
    let header = blocks.next().unwrap();
    let setup = if session {
        "session_setup_s="
    } else {
        "prepare_s="
    };
    let setup_s = header
        .split_ascii_whitespace()
        .find_map(|s| s.strip_prefix(setup))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.)
        .ok_or_else(|| Error::other("Missing setup timing"))?;
    let blocks: Vec<_> = blocks.collect();
    if blocks.len() != job.rows.len() {
        return Err(Error::other("Wrong request count"));
    }
    let mut samples = Vec::new();
    for (index, (r, block)) in job.rows.iter().zip(blocks).enumerate() {
        let block = format!("{marker}{block}");
        let data = fields(&block)?;
        let invalid = || Error::other(format!("Invalid generation for {}", r.tag));
        let number = |key: &str| {
            data.get(key)
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or_else(invalid)
        };
        let timing = |key: &str| {
            data.get(key)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.)
                .ok_or_else(invalid)
        };
        let count = number("output_tokens")?;
        let mut lines = block.lines().filter_map(|line| line.strip_prefix("ids "));
        let ids = lines
            .next()
            .ok_or_else(invalid)?
            .split_ascii_whitespace()
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| invalid())?;
        let stop = *data.get("stop_reason").ok_or_else(invalid)?;
        let (first, wall, reset) = (timing("ttft_s")?, timing("wall_s")?, timing("reset_s")?);
        if lines.next().is_some()
            || number("request")? as usize != index + 1
            || number("repeat")? != 1
            || number("input_tokens")? as usize != r.ids.split_whitespace().count()
            || count == 0
            || count > r.cap
            || ids.len() != count as usize
            || !(stop == "eos" || (stop == "max_new_tokens" && count == r.cap))
            || first == 0.
            || first > wall
            || (count > 1 && first == wall)
            || (index > 0 && reset == 0.)
        {
            return Err(invalid());
        }
        let mut signature = json!({"ids":ids,"stop_reason":stop});
        if session {
            let hidden = number("terminal_id_hidden")?;
            let callbacks = number("callbacks")?;
            if hidden > 1
                || callbacks.checked_add(hidden) != Some(count)
                || (hidden == 1 && stop != "eos")
            {
                return Err(invalid());
            }
            signature["callbacks"] = json!(callbacks);
            signature["terminal_id_hidden"] = json!(hidden);
        }
        let rate = if count > 1 {
            (count - 1) as f64 / (wall - first)
        } else {
            0.
        };
        let record = json!({"tag":r.tag,"index":index+1,"cap":r.cap,"input":number("input_tokens")?,
            "output":count,"result":signature,"wall_s":wall,"ttft_s":first,"reset_s":reset,
            "setup_s":(index==0).then_some(setup_s),"output_tok_s":count as f64/wall,
            "post_first_tok_s":(count>1).then_some(rate)});
        samples.push(Sample {
            tag: r.tag.clone(),
            signature,
            record,
            count,
            rate,
        });
    }
    Ok(samples)
}
