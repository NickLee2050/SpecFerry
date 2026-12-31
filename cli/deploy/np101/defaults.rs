//! Non-null generation defaults from the pinned Transformers 5.16.1 reference.
//! Sequence limits and special token IDs are resolved by each adapter.
use serde_json::{json, Value};

pub fn generation_defaults() -> Value {
  json!({
    "min_length":0,
    "early_stopping":false,
    "do_sample":false,
    "num_beams":1,
    "use_cache":true,
    "temperature":1.0,
    "top_k":50,
    "top_p":1.0,
    "typical_p":1.0,
    "epsilon_cutoff":0.0,
    "eta_cutoff":0.0,
    "repetition_penalty":1.0,
    "encoder_repetition_penalty":1.0,
    "length_penalty":1.0,
    "no_repeat_ngram_size":0,
    "remove_invalid_values":false,
    "num_return_sequences":1,
    "output_attentions":false,
    "output_hidden_states":false,
    "output_scores":false,
    "return_dict_in_generate":false,
    "encoder_no_repeat_ngram_size":0,
    "num_assistant_tokens":20,
    "num_assistant_tokens_schedule":"constant",
    "assistant_confidence_threshold":0.4,
    "assistant_lookbehind":10,
    "target_lookbehind":10,
    "diversity_penalty":0.0,
    "num_beam_groups":1
  })
}
