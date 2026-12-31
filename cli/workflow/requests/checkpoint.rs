//! Text-only, non-thinking requests for one pinned Qwen checkpoint.
//! Check the template as well as the vocabulary before using its text specialization.
use super::Query;
use std::{fs, path::Path};
use tokenizers::Tokenizer;

pub(super) const CHECKPOINT: &str = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a";
pub(super) const STOP_IDS: [u32; 2] = [248046, 248044];
const CONTROL: u32 = STOP_IDS[1];
const MISMATCH: &str = "Missing or mismatched Qwen3.5-9B tokenizer or chat template";

pub(crate) struct TextTokenizer(Tokenizer);

// Match Jinja's Python str.strip(), including the four ASCII information separators.
pub(super) fn trim(text: &str) -> &str {
  text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn message(prompt: &mut String, role: &str, body: &str) {
  prompt.push_str("<|im_start|>");
  prompt.push_str(role);
  prompt.push('\n');
  prompt.push_str(body);
  prompt.push_str("<|im_end|>\n");
}

// History is alternating plain user/assistant text. Prior empty thinking blocks disappear
// when a new query is rendered. The complete text must be re-encoded across boundaries.
fn format_prompt(history: &[(&str, String)], user: &str) -> Query<String> {
  let mut prompt = String::new();
  for (question, answer) in history {
    message(&mut prompt, "user", trim(question));
    let body = trim(answer);
    let visible = body
      .rsplit_once("</think>")
      .map_or(body, |(_, t)| t.trim_start_matches('\n'));
    message(&mut prompt, "assistant", visible);
  }
  let user = trim(user);
  if user.starts_with("<tool_response>") && user.ends_with("</tool_response>") {
    return Err("Tool responses are not plain user turns".into());
  }
  message(&mut prompt, "user", user);
  prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
  Ok(prompt)
}

impl TextTokenizer {
  pub(crate) fn load(root: &Path) -> Query<Self> {
    let template = fs::read_to_string(root.join("chat_template.jinja")).map_err(|_| MISMATCH)?;
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    let sample = env
      .render_str(
        &template,
        minijinja::context!(
          messages=>[serde_json::json!({"role":"user","content":"Test"})],
          add_generation_prompt=>true,enable_thinking=>false
        ),
      )
      .map_err(|_| MISMATCH)?;
    if sample != format_prompt(&[], "Test")? {
      return Err(MISMATCH.into());
    }
    tokenizers::utils::parallelism::set_parallelism(false);
    let tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).map_err(|_| MISMATCH)?;
    for (symbol, id) in [
      ("<|im_start|>", 248045),
      ("<|im_end|>", STOP_IDS[0]),
      ("<|endoftext|>", STOP_IDS[1]),
    ] {
      if tokenizer.token_to_id(symbol) != Some(id) {
        return Err(MISMATCH.into());
      }
    }
    Ok(Self(tokenizer))
  }

  pub(super) fn encode(&self, text: &str) -> Query<Vec<u32>> {
    self
      .0
      .encode(text, false)
      .map(|x| x.get_ids().to_vec())
      .map_err(|_| "Cannot encode dialogue".into())
  }

  pub(super) fn question_len(&self, user: &str) -> Query<usize> {
    let ids = self.encode(trim(user))?;
    if ids.is_empty() || ids.iter().any(|&id| id >= CONTROL) {
      return Err("Invalid dialogue text, empty answer, control token or incomplete UTF-8".into());
    }
    Ok(ids.len())
  }

  pub(super) fn prompt(&self, history: &[(&str, String)], user: &str) -> Query<Vec<u32>> {
    self.encode(&format_prompt(history, user)?)
  }

  pub(super) fn answer(&self, ids: &[u32]) -> Result<String, &'static str> {
    let body = match ids.split_last() {
      Some((last, body)) if STOP_IDS.contains(last) => body,
      _ => ids,
    };
    let vocab = self.0.get_vocab_size(true);
    if body.iter().any(|&id| id as usize >= vocab) {
      return Err("invalid_id");
    }
    if body.iter().any(|&id| id >= CONTROL) {
      return Err("control_token");
    }
    let text = self.0.decode(body, false).map_err(|_| "invalid_utf8")?;
    if trim(&text).is_empty() {
      return Err("empty");
    }
    if text.contains('\u{fffd}') {
      return Err("invalid_utf8");
    }
    if text
      .chars()
      .any(|c| c < ' ' && !matches!(c, '\t' | '\n' | '\r'))
    {
      return Err("control_character");
    }
    // Several valid tokens can spell a single reserved token.
    if self
      .encode(&text)
      .map_err(|_| "invalid_utf8")?
      .iter()
      .any(|&id| id >= CONTROL)
    {
      return Err("control_text");
    }
    Ok(text)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_pending_assistant_keeps_the_empty_thinking_block() {
    let prior = [(" A\n", " <think>hidden</think>\n\nB ".to_string())];
    assert_eq!(
      format_prompt(&prior, "\u{1c}C\n").unwrap(),
      concat!(
        "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\nB<|im_end|>\n",
        "<|im_start|>user\nC<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
      )
    );
    assert!(format_prompt(&[], "<tool_response>X</tool_response>").is_err());
  }
}
