// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kimi-K3's output format ("XTML"): channels and tool calls as
//! `<|open|>tag attr="v"<|sep|>…<|close|>tag<|sep|>`. A reply is
//!
//! ```text
//! [<|open|>think<|sep|>]reasoning<|close|>think<|sep|>
//! <|open|>response<|sep|>answer<|close|>response<|sep|>
//! <|open|>tools<|sep|>
//!   <|open|>call tool="name" index="1"<|sep|>
//!     <|open|>argument key="k" type="number"<|sep|>1<|close|>argument<|sep|>
//!     (or <|open|>json type="object"<|sep|>{…}<|close|>json<|sep|>)
//!   <|close|>call<|sep|>
//! <|close|>tools<|sep|>
//! ```
//!
//! (the generation prompt already opens the think channel, so the reply
//! usually starts inside it). [`split`] recovers `(reasoning, content, calls)`
//! the way vLLM's `kimi_k3` reasoning + tool parsers do: argument values are
//! the raw text for `type="string"` and JSON otherwise, attribute values are
//! HTML-unescaped, whitespace inside a marker (`<|open|> response <|sep|>`) is
//! tolerated, and an unfinished tool block never leaks into the content.

use crate::tool_parse::ToolCall;
use serde_json::{Map, Value};

const OPEN: &str = "<|open|>";
const CLOSE: &str = "<|close|>";
const SEP: &str = "<|sep|>";

/// A parsed Kimi-K3 reply.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KimiOutput {
    /// The think channel (`None` when the reply has none).
    pub reasoning: Option<String>,
    /// The response channel (or, without one, the text outside the channels).
    pub content: String,
    pub calls: Vec<ToolCall>,
}

/// Whether `text` uses Kimi-K3's channel markers.
pub fn is_kimi_output(text: &str) -> bool {
    text.contains(SEP) && (text.contains(OPEN) || text.contains(CLOSE))
}

/// Split a reply into reasoning, content and tool calls.
pub fn split(text: &str) -> KimiOutput {
    let text = normalize_markers(text);
    let mut rest = text.as_str();
    let mut out = KimiOutput::default();

    let think_close = format!("{CLOSE}think{SEP}");
    if let Some(i) = rest.find(&think_close) {
        let r = rest[..i]
            .strip_prefix(&format!("{OPEN}think{SEP}"))
            .unwrap_or(&rest[..i]);
        out.reasoning = Some(r.to_string());
        rest = &rest[i + think_close.len()..];
    } else if let Some(r) = rest.strip_prefix(&format!("{OPEN}think{SEP}")) {
        // unfinished reasoning: all of it is reasoning
        out.reasoning = Some(r.to_string());
        return out;
    }

    let tools_open = format!("{OPEN}tools{SEP}");
    let (head, tools) = match rest.find(&tools_open) {
        Some(i) => (&rest[..i], Some(&rest[i + tools_open.len()..])),
        None => (rest, None),
    };
    out.content = match channel(head, "response") {
        Some(c) => c.to_string(),
        None => head.trim_end_matches("<|end_of_msg|>").to_string(),
    };
    if let Some(t) = tools {
        out.calls = parse_calls(t);
    }
    out
}

/// The text of the `tag` channel in `s` (to the end when it is unterminated).
fn channel<'a>(s: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("{OPEN}{tag}{SEP}");
    let i = s.find(&open)? + open.len();
    let close = format!("{CLOSE}{tag}{SEP}");
    Some(match s[i..].find(&close) {
        Some(j) => &s[i..i + j],
        None => &s[i..],
    })
}

/// Drop spaces between a marker and its tag name / around `<|sep|>`
/// (`<|open|> response <|sep|>` → `<|open|>response<|sep|>`).
fn normalize_markers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(['<']) {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let marker = [OPEN, CLOSE].into_iter().find(|m| rest.starts_with(m));
        let Some(m) = marker else {
            out.push('<');
            rest = &rest[1..];
            continue;
        };
        // marker, then the tag up to <|sep|>: trim the tag part
        let after = &rest[m.len()..];
        match after.find(SEP) {
            Some(j) if !after[..j].contains(OPEN) && !after[..j].contains(CLOSE) => {
                out.push_str(m);
                out.push_str(after[..j].trim());
                out.push_str(SEP);
                rest = &after[j + SEP.len()..];
            }
            _ => {
                out.push_str(m);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Complete `<|open|>call …<|close|>call<|sep|>` blocks; an unfinished last
/// call is dropped.
fn parse_calls(s: &str) -> Vec<ToolCall> {
    let call_open = format!("{OPEN}call");
    let call_close = format!("{CLOSE}call{SEP}");
    let mut calls = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find(&call_open) {
        let after = &rest[i + call_open.len()..];
        let Some(h) = after.find(SEP) else { break };
        let attrs = attributes(&after[..h]);
        let body_start = &after[h + SEP.len()..];
        let Some(end) = body_start.find(&call_close) else {
            break;
        };
        let body = &body_start[..end];
        rest = &body_start[end + call_close.len()..];
        let Some(name) = attrs
            .iter()
            .find(|(k, _)| k == "tool")
            .map(|(_, v)| v.clone())
        else {
            continue;
        };
        calls.push(ToolCall {
            name,
            arguments: arguments(body),
        });
    }
    calls
}

/// The arguments object of a call body.
fn arguments(body: &str) -> Value {
    // `<|open|>json type="object"<|sep|>{…}<|close|>json<|sep|>`
    if let Some(i) = body.find(&format!("{OPEN}json"))
        && let Some(h) = body[i..].find(SEP)
    {
        let start = i + h + SEP.len();
        let close = format!("{CLOSE}json{SEP}");
        let j = &body[start..body[start..].find(&close).map_or(body.len(), |e| start + e)];
        return serde_json::from_str(j).unwrap_or_else(|_| Value::String(j.to_string()));
    }
    let mut map = Map::new();
    let arg_open = format!("{OPEN}argument");
    let arg_close = format!("{CLOSE}argument{SEP}");
    let mut rest = body;
    while let Some(i) = rest.find(&arg_open) {
        let after = &rest[i + arg_open.len()..];
        let Some(h) = after.find(SEP) else { break };
        let attrs = attributes(&after[..h]);
        let value_start = &after[h + SEP.len()..];
        let Some(end) = value_start.find(&arg_close) else {
            break;
        };
        let raw = &value_start[..end];
        rest = &value_start[end + arg_close.len()..];
        let get = |k: &str| attrs.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
        let Some(key) = get("key") else { continue };
        let value = match get("type") {
            Some("string") | None => Value::String(raw.to_string()),
            Some(_) => serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string())),
        };
        map.insert(key.to_string(), value);
    }
    Value::Object(map)
}

/// `name="v" other="w"` → pairs, values HTML-unescaped. Values may contain
/// any character but `"` (which the renderer escapes).
fn attributes(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = s.trim();
    while let Some(eq) = rest.find("=\"") {
        let name = rest[..eq].trim().to_string();
        let v = &rest[eq + 2..];
        let Some(q) = v.find('"') else { break };
        out.push((name, unescape(&v[..q])));
        rest = v[q + 1..].trim_start();
    }
    out
}

fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&amp;", "&")
}

/// Text added to each channel by one [`KimiStream::push`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamDelta {
    pub reasoning: String,
    pub content: String,
}

/// [`split`] for a reply arriving piece by piece: each [`KimiStream::push`]
/// returns what the think and response channels gained, holding back a marker
/// that is only partly there, so no marker text reaches either channel. Tool
/// calls come out of [`KimiStream::finish`].
#[derive(Debug, Clone)]
pub struct KimiStream {
    buf: String,
    starts_in_think: bool,
    sent_reasoning: usize,
    sent_content: usize,
}

impl KimiStream {
    /// `starts_in_think`: the prompt ended inside the think channel
    /// (`…<|open|>think<|sep|>`, the template's generation prompt with
    /// thinking on), so the reply begins with reasoning and no opening marker.
    pub fn new(starts_in_think: bool) -> Self {
        Self {
            buf: String::new(),
            starts_in_think,
            sent_reasoning: 0,
            sent_content: 0,
        }
    }

    /// Whether a rendered prompt ends inside the think channel.
    pub fn prompt_opens_think(prompt_tail: &str) -> bool {
        prompt_tail.ends_with(&format!("{OPEN}think{SEP}"))
    }

    pub fn push(&mut self, text: &str) -> StreamDelta {
        self.buf.push_str(text);
        let n = safe_len(&self.buf);
        let view = self.view(n);
        let o = split(&view);
        // before the response channel opens, nothing outside it is content
        let content = match channel(&normalize_markers(&view), "response") {
            Some(_) => o.content,
            None => String::new(),
        };
        self.delta(o.reasoning.unwrap_or_default(), content)
    }

    /// The rest of the channels and the tool calls, once generation ended.
    pub fn finish(mut self) -> (StreamDelta, Vec<ToolCall>) {
        let view = self.view(self.buf.len());
        let o = split(&view);
        let d = self.delta(o.reasoning.unwrap_or_default(), o.content);
        (d, o.calls)
    }

    fn view(&self, n: usize) -> String {
        let body = &self.buf[..n];
        if self.starts_in_think {
            format!("{OPEN}think{SEP}{body}")
        } else {
            body.to_string()
        }
    }

    fn delta(&mut self, reasoning: String, content: String) -> StreamDelta {
        let take = |full: &str, sent: &mut usize| -> String {
            if full.len() > *sent && full.is_char_boundary(*sent) {
                let d = full[*sent..].to_string();
                *sent = full.len();
                d
            } else {
                String::new()
            }
        };
        StreamDelta {
            reasoning: take(&reasoning, &mut self.sent_reasoning),
            content: take(&content, &mut self.sent_content),
        }
    }
}

/// Length of the prefix of `buf` free of a cut-off marker: a trailing partial
/// `<|open|>` / `<|close|>` / `<|sep|>` / `<|end_of_msg|>`, or a channel
/// marker whose `<|sep|>` has not arrived yet.
fn safe_len(buf: &str) -> usize {
    const MARKERS: [&str; 4] = [OPEN, CLOSE, SEP, "<|end_of_msg|>"];
    // a marker cut off at the end
    let mut n = buf.len();
    for (i, _) in buf.match_indices('<').rev().take(4) {
        let tail = &buf[i..];
        if MARKERS
            .iter()
            .any(|m| m.len() > tail.len() && m.starts_with(tail))
        {
            n = i;
            break;
        }
    }
    // then an open/close marker still waiting for its <|sep|>
    let head = &buf[..n];
    match [OPEN, CLOSE].iter().filter_map(|m| head.rfind(m)).max() {
        Some(i) if !head[i..].contains(SEP) => i,
        _ => n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn arg(k: &str, t: &str, v: &str) -> String {
        format!("{OPEN}argument key=\"{k}\" type=\"{t}\"{SEP}{v}{CLOSE}argument{SEP}")
    }
    fn call(tool: &str, i: usize, args: &[String]) -> String {
        format!(
            "{OPEN}call tool=\"{tool}\" index=\"{i}\"{SEP}{}{CLOSE}call{SEP}",
            args.concat()
        )
    }
    fn response(c: &str) -> String {
        format!("{OPEN}response{SEP}{c}{CLOSE}response{SEP}")
    }
    fn tools(calls: &[String]) -> String {
        format!("{OPEN}tools{SEP}{}{CLOSE}tools{SEP}", calls.concat())
    }

    // The cases of vLLM's tests/tool_use/test_kimi_k3_tool_parser.py.
    #[test]
    fn response_and_typed_arguments() {
        let out = split(
            &(response("answer")
                + &tools(&[call(
                    "calc",
                    1,
                    &[
                        arg("x", "number", "1"),
                        arg("flag", "boolean", "true"),
                        arg("text", "string", "raw"),
                    ],
                )])),
        );
        assert_eq!(out.content, "answer");
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "calc");
        assert_eq!(
            out.calls[0].arguments,
            json!({"x": 1, "flag": true, "text": "raw"})
        );
    }

    #[test]
    fn reasoning_then_calls() {
        let out = split(
            &(format!("{OPEN}think{SEP}step{CLOSE}think{SEP}")
                + &response("answer")
                + &tools(&[call("calc", 1, &[arg("x", "number", "1")])])),
        );
        assert_eq!(out.reasoning.as_deref(), Some("step"));
        assert_eq!(out.content, "answer");
        assert_eq!(out.calls[0].arguments, json!({"x": 1}));
    }

    #[test]
    fn reply_starting_inside_the_think_channel() {
        let out = split(&format!(
            "step{CLOSE}think{SEP}{}<|end_of_msg|>",
            response("hi")
        ));
        assert_eq!(out.reasoning.as_deref(), Some("step"));
        assert_eq!(out.content, "hi");
        assert!(out.calls.is_empty());
    }

    #[test]
    fn unescapes_attributes_and_allows_less_than() {
        let out = split(&tools(&[call(
            "a&amp;b&quot;c",
            1,
            &[arg("k&amp;q", "string", "v")],
        )]));
        assert_eq!(out.calls[0].name, "a&b\"c");
        assert_eq!(out.calls[0].arguments, json!({"k&q": "v"}));
        let out = split(&tools(&[call(
            "calc<beta",
            1,
            &[arg("foo<bar", "string", "raw")],
        )]));
        assert_eq!(out.calls[0].name, "calc<beta");
        assert_eq!(out.calls[0].arguments, json!({"foo<bar": "raw"}));
    }

    #[test]
    fn whitespace_degraded_markers() {
        let out = split(&format!(
            "{OPEN} response {SEP}answer{CLOSE} response {SEP}"
        ));
        assert!(out.calls.is_empty());
        assert_eq!(out.content, "answer");
    }

    #[test]
    fn truncated_tools_do_not_leak() {
        let out = split(
            &(response("answer")
                + &format!(
                    "{OPEN}tools{SEP}{OPEN}call tool=\"calc\" index=\"1\"{SEP}{OPEN}argument key=\"x\""
                )),
        );
        assert_eq!(out.content, "answer");
        assert!(out.calls.is_empty());
    }

    #[test]
    fn json_block_arguments() {
        let out = split(&tools(&[format!(
            "{OPEN}call tool=\"f\" index=\"1\"{SEP}{OPEN}json type=\"object\"{SEP}{{\"a\":[1,2]}}{CLOSE}json{SEP}{CLOSE}call{SEP}"
        )]));
        assert_eq!(out.calls[0].arguments, json!({"a": [1, 2]}));
    }

    #[test]
    fn stream_never_shows_markers_and_adds_up() {
        let reply = format!(
            "let me think{CLOSE}think{SEP}{OPEN}response{SEP}It is 4.{CLOSE}response{SEP}{}<|end_of_msg|>",
            tools(&[call("calc", 1, &[arg("x", "number", "2")])])
        );
        // feed it in awkward pieces, cutting through markers
        let mut st = KimiStream::new(true);
        let (mut r, mut c) = (String::new(), String::new());
        let bytes: Vec<char> = reply.chars().collect();
        for piece in bytes.chunks(3) {
            let d = st.push(&piece.iter().collect::<String>());
            assert!(
                !d.reasoning.contains("<|") && !d.content.contains("<|"),
                "{d:?}"
            );
            r += &d.reasoning;
            c += &d.content;
        }
        let (d, calls) = st.finish();
        r += &d.reasoning;
        c += &d.content;
        assert_eq!(r, "let me think");
        assert_eq!(c, "It is 4.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"x": 2}));
        assert!(KimiStream::prompt_opens_think(&format!(
            "x{OPEN}think{SEP}"
        )));
    }
}
