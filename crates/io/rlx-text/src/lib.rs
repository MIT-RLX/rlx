// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX text: tokenizer + chat template + sampling helpers.
//!
//! Promoted from `rlx-models/crates/rlx-cli` so that downstream LM apps
//! (server, web playground, training tools) have one published crate to
//! depend on without taking the CLI helper layer.

pub mod chat;
pub mod detokenize;
pub mod kimi_k3;
pub mod model_codec;
pub mod sampling;
pub mod tiktoken;
pub mod tokenizer;
pub mod tool_parse;
pub mod tool_plan;

pub use chat::{
    ChatMessage, ChatRenderOptions, ChatTemplate, ChatTemplateSource, auto_chat_template,
    builtin_chat_template, builtin_chat_template_for_dir,
};
pub use detokenize::{
    DetokenizerState, INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET, StreamingDetokenizer,
    incremental_emit, tail_seed_slice,
};
pub use model_codec::{ModelTokenizer, install_model_tokenizer, model_tokenizer};
pub use rlx_runtime::SampleOpts;
pub use sampling::{argmax, sample_next};
pub use tiktoken::{TikTokenSpec, load_tiktoken, load_tiktoken_dir};
pub use tokenizer::{TokenizerHandle, decode_ids, load_tokenizer};
pub use tool_parse::{ToolCall, ToolFormat};
pub use tool_plan::{DirectAnswer, PlannedCall, PlannedStep, RoundReview, ToolIntent, ToolPlan};
