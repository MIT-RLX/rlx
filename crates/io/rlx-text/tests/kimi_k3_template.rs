// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The bundled Kimi-K3 chat template renders vLLM's reference requests exactly as
//! Moonshot's `encoding_k3.py` does (`fixtures/kimi_k3/*`): tools, tool history
//! with `tool_choice`, thinking on/off and effort, images, response format.

use rlx_text::{ChatRenderOptions, builtin_chat_template};
use serde_json::Value;

fn check(name: &str) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/kimi_k3");
    let input: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{name}_input.json")).unwrap())
            .unwrap();
    let want = std::fs::read_to_string(format!("{dir}/{name}_output.txt")).unwrap();
    let t = builtin_chat_template("kimi_k3").expect("bundled template");
    let mut extra = input["template_kwargs"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    // one prompt per image, as the caller supplies it (vLLM: the media pad)
    let images = input["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter(|p| matches!(p["type"].as_str(), Some("image" | "image_url")))
        .count();
    if images > 0 {
        extra.insert(
            "image_prompts".into(),
            serde_json::json!(vec!["<|media_pad|>"; images]),
        );
    }
    for key in ["tool_choice", "response_format"] {
        if let Some(v) = input.get(key) {
            extra.insert(key.into(), v.clone());
        }
    }
    let opts = ChatRenderOptions {
        add_generation_prompt: input["add_generation_prompt"].as_bool().unwrap_or(true),
        tools: input["tools"].as_array().cloned().unwrap_or_default(),
        extra,
        ..Default::default()
    };
    // As `rlx-serve` (and vLLM) hand tool calls to templates: arguments that
    // are a JSON object string arrive parsed.
    let mut messages = input["messages"].as_array().unwrap().clone();
    for m in &mut messages {
        for call in m["tool_calls"].as_array_mut().into_iter().flatten() {
            let args = &mut call["function"]["arguments"];
            if let Some(v) = args
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .filter(Value::is_object)
            {
                *args = v;
            }
        }
    }
    let messages = &messages;
    let got = t
        .render_json_with_options(messages, opts)
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    assert_eq!(got, want, "{name}");
}

#[test]
fn tools_history_and_required() {
    check("tools_history_and_required");
}

#[test]
fn controls_thinking_off() {
    check("controls_thinking_off");
}

#[test]
fn dynamic_system_tool_declare() {
    check("dynamic_system_tool_declare");
}

#[test]
fn dynamic_only_tool_declare() {
    check("dynamic_only_tool_declare");
}

#[test]
fn history_preserve_and_image() {
    check("history_preserve_and_image");
}
