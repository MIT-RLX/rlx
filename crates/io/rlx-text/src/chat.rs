// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Chat-template engine for RLX runners.
//!
//! Replaces `LlamaModel::apply_chat_template` (llama-cpp-4) end-to-end. Two
//! sources: an inline Jinja2 string, or `tokenizer.chat_template` (and
//! `tokenizer.ggml.chat_template`) read directly from a GGUF file's
//! metadata. Rendering uses `minijinja`.
//!
//! BOS/EOS strings are looked up via `tokenizer.ggml.bos_token_id` /
//! `eos_token_id` against the `tokenizer.ggml.tokens` array (the GGUF
//! convention).

use anyhow::{Context, Result, anyhow};
use minijinja::value::{Enumerator, Object};
use minijinja::{Environment, Error as JinjaError, ErrorKind, State, Value};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value as JsonValue;
use std::path::Path;
use std::sync::Arc;

/// Convenience for the M3 auto-dispatch family: load the chat template
/// + BOS/EOS strings directly from a GGUF path.
///
/// Alias for [`ChatTemplate::from_gguf`]. Use `rlx_models::run::auto_chat_template(path)`
/// next to `rlx_models::run::auto_runner(path)`.
pub fn auto_chat_template(path: &Path) -> Result<ChatTemplate> {
    ChatTemplate::from_gguf(path)
}

/// One chat turn. `role` is conventionally one of `system`, `user`,
/// `assistant`, `tool` — but templates can accept anything.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Extra Jinja variables for templates that need more than the ChatML
/// baseline (Gemma 4 thinking channel, tool schemas, …).
#[derive(Debug, Clone)]
pub struct ChatRenderOptions {
    pub add_generation_prompt: bool,
    /// Gemma 4 unified templates gate the `<|think|>` prefix and thought
    /// channel on this flag (HF `enable_thinking`, default true for IT).
    pub enable_thinking: bool,
    /// OpenAI-style tool specifications, exposed to the template as `tools`.
    ///
    /// Chat templates for tool-capable models (Qwen3, Llama 3.x, Mistral, …)
    /// branch on `tools` to emit a system block describing the callable
    /// functions. Leaving it unset meant that branch never fired, so a caller
    /// that passed tools got a model that had never been told about them — it
    /// answers in prose and the tools look broken rather than unsupported.
    pub tools: Vec<JsonValue>,
    /// Any other template variables (HF `chat_template_kwargs`): Kimi-K3's
    /// `thinking` / `thinking_effort` / `tool_choice`, … A key here shadows the
    /// built-in variable of the same name.
    pub extra: serde_json::Map<String, JsonValue>,
}

impl Default for ChatRenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: false,
            tools: Vec::new(),
            extra: serde_json::Map::new(),
        }
    }
}

/// Kimi-K3's chat template (`templates/kimi_k3.jinja`); the checkpoint ships
/// its renderer as Python (`encoding_k3.py`) and no Jinja template.
pub const KIMI_K3_TEMPLATE: &str = include_str!("../templates/kimi_k3.jinja");

/// A bundled chat template for an HF `config.json` `model_type` whose
/// checkpoint carries none (Kimi-K3 / K3.1).
pub fn builtin_chat_template(model_type: &str) -> Option<ChatTemplate> {
    match model_type {
        "kimi_k3" | "kimi_k31" => ChatTemplate::from_source(KIMI_K3_TEMPLATE)
            .ok()
            .map(|t| t.with_tokens(Some("[BOS]".into()), Some("[EOS]".into()))),
        _ => None,
    }
}

/// [`builtin_chat_template`] for the `model_type` in `dir/config.json`.
pub fn builtin_chat_template_for_dir(dir: &Path) -> Option<ChatTemplate> {
    let cfg: JsonValue =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    builtin_chat_template(cfg.get("model_type")?.as_str()?)
}

impl ChatTemplate {
    /// Whether this template has a `tools` branch.
    ///
    /// Checked against the template source because that is the only honest
    /// signal available: a template with no `tools` reference will silently
    /// ignore anything passed, and a caller needs to be able to say
    /// "this model cannot do tool calling" rather than answer as if it had.
    pub fn supports_tools(&self) -> bool {
        self.source_text.contains("tools")
    }
}

impl ChatRenderOptions {
    pub fn user_turn(add_generation_prompt: bool) -> Self {
        Self {
            add_generation_prompt,
            ..Self::default()
        }
    }

    pub fn gemma4_thinking(add_generation_prompt: bool) -> Self {
        Self {
            add_generation_prompt,
            enable_thinking: true,
            ..Self::default()
        }
    }
}

/// HF chat templates call `.get(key)` / `.get(key, default)` on message
/// dicts. minijinja maps from `serde_json` do not expose that method —
/// wrap them so Gemma 4 / tool-use templates render.
#[derive(Debug, Clone)]
struct GettableValue(JsonValue);

impl GettableValue {
    fn from_json(v: JsonValue) -> Value {
        match v {
            // Arrays become real minijinja sequences, not wrapped objects. A
            // wrapper only answers `get_value`, which is indexing — `{% for %}`
            // over it yields nothing, so a nested array (an assistant turn's
            // `tool_calls`, a multi-part `content`) rendered as empty with no
            // error. Objects stay wrapped, because that is what gives templates
            // the `.get(key)` method they call.
            JsonValue::Array(items) => Value::from(
                items
                    .into_iter()
                    .map(Self::from_json)
                    .collect::<Vec<Value>>(),
            ),
            JsonValue::Object(_) => Value::from_object(Self(v)),
            JsonValue::String(s) => Value::from(s),
            JsonValue::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::from(i)
                } else if let Some(u) = n.as_u64() {
                    Value::from(u)
                } else if let Some(f) = n.as_f64() {
                    Value::from(f)
                } else {
                    Value::from(n.to_string())
                }
            }
            JsonValue::Bool(b) => Value::from(b),
            JsonValue::Null => Value::from(()),
        }
    }
}

impl Object for GettableValue {
    // A wrapped dict has to list its keys. minijinja's default enumerator for
    // a map-shaped object is *empty*, so every wrapped message was falsy and
    // iterated nothing: Qwen3.5's `{% if loop.previtem and … %}` never opened
    // the `<|im_start|>user` turn around a tool result, and
    // `{% for name in tool_call.arguments %}` rendered no parameters.
    fn enumerate(self: &Arc<Self>) -> Enumerator {
        match &self.0 {
            JsonValue::Object(map) => {
                Enumerator::Values(map.keys().map(|k| Value::from(k.as_str())).collect())
            }
            _ => Enumerator::NonEnumerable,
        }
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        match &self.0 {
            JsonValue::Object(map) => {
                let k = key.as_str()?;
                map.get(k).map(|v| GettableValue::from_json(v.clone()))
            }
            // Arrays never reach here: `from_json` turns them into sequences.
            _ => None,
        }
    }

    fn call_method(
        self: &Arc<Self>,
        _state: &State<'_, '_>,
        name: &str,
        args: &[Value],
    ) -> Result<Value, JinjaError> {
        // Python dict methods that templates call: d1/LFM2 iterate tool-call
        // arguments with `for k, v in args.items()`.
        if let ("items" | "keys" | "values", JsonValue::Object(map)) = (name, &self.0) {
            let entry = |(k, v): (&String, &JsonValue)| match name {
                "items" => Value::from(vec![Value::from(k.as_str()), Self::from_json(v.clone())]),
                "keys" => Value::from(k.as_str()),
                _ => Self::from_json(v.clone()),
            };
            return Ok(Value::from(map.iter().map(entry).collect::<Vec<_>>()));
        }
        if name != "get" {
            return Err(JinjaError::new(
                ErrorKind::UnknownMethod,
                format!("GettableValue has no method named {name}"),
            ));
        }
        let key = args
            .first()
            .and_then(|v| v.as_str())
            .ok_or_else(|| JinjaError::new(ErrorKind::InvalidOperation, "get() needs a key"))?;
        // Python's `dict.get` returns `None` for a missing key, not undefined:
        // templates test `d.get(k) is not none` (Kimi-K3), which is true of
        // undefined and took the wrong branch.
        let default = args.get(1).cloned().unwrap_or(Value::from(()));
        Ok(match &self.0 {
            JsonValue::Object(map) => map
                .get(key)
                .map(|v| GettableValue::from_json(v.clone()))
                .unwrap_or(default),
            _ => default,
        })
    }

    // `{{ tool_call.arguments }}` prints the dict the way HF's
    // `apply_chat_template` (Python `str()`) does, which is the prompt the model
    // was trained on. It used to print `{...}`, dropping every argument.
    fn render(self: &Arc<Self>, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&python_repr(&self.0))
    }
}

/// Python's `repr()` of a JSON value: `{'city': 'Paris', 'ok': True}`.
fn python_repr(v: &JsonValue) -> String {
    match v {
        JsonValue::String(s) => {
            let quote = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::with_capacity(s.len() + 2);
            out.push(quote);
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        JsonValue::Number(n) => python_number(n),
        JsonValue::Bool(true) => "True".into(),
        JsonValue::Bool(false) => "False".into(),
        JsonValue::Null => "None".into(),
        JsonValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(python_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        JsonValue::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        python_repr(&JsonValue::String(k.clone())),
                        python_repr(v)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
        }
    }
}

/// Where a [`ChatTemplate`] was loaded from. Useful for diagnostics and
/// for letting a caller round-trip the source string into config.
#[derive(Debug, Clone)]
pub enum ChatTemplateSource {
    Inline,
    GgufMetadata(String),
}

/// Compiled Jinja chat template + BOS/EOS strings.
pub struct ChatTemplate {
    env: Environment<'static>,
    source_text: String,
    source_kind: ChatTemplateSource,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

const TEMPLATE_NAME: &str = "chat";

/// HF's `{% generation %}…{% endgeneration %}` (transformers' assistant-mask
/// extension, LFM2's and SmolLM3's templates) marks the assistant's tokens for
/// a training mask and renders its body as is. MiniJinja has no such tag, so
/// each becomes `{% if true %}` / `{% endif %}`, whitespace control kept.
fn hf_generation_blocks(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open) = rest.find("{%") {
        let Some(close) = rest[open..].find("%}").map(|c| open + c) else {
            break;
        };
        let inner = &rest[open + 2..close];
        let lead = inner.len() - inner.trim_start_matches(['-', '+']).len();
        let trail = inner.len() - inner.trim_end_matches(['-', '+']).len();
        let core = inner[lead..inner.len() - trail].trim();
        let swap = match core {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        out.push_str(&rest[..open + 2]);
        match swap {
            Some(tag) => {
                out.push_str(&inner[..lead]);
                out.push(' ');
                out.push_str(tag);
                out.push(' ');
                out.push_str(&inner[inner.len() - trail..]);
            }
            None => out.push_str(inner),
        }
        out.push_str("%}");
        rest = &rest[close + 2..];
    }
    out.push_str(rest);
    out
}

fn build_env(source: String) -> Result<Environment<'static>> {
    let source = hf_generation_blocks(&source);
    let mut env = Environment::new();
    // transformers renders chat templates with these two options.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    // MiniJinja calls `none` iterable; jinja2 does not.
    env.add_test("iterable", |v: &Value| !v.is_none() && v.try_iter().is_ok());
    // HF templates occasionally call `raise_exception(msg)` for invariant
    // checks (e.g. "system must come first"). Wire it to a Jinja error.
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<Value, JinjaError> {
            Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
        },
    );
    // Llama 3.x, Granite and Mistral Small templates stamp today's date with
    // `strftime_now(fmt)` when the caller passes no `date_string`; without it
    // they fail to render at all.
    env.add_function(
        "strftime_now",
        |fmt: String| -> Result<String, JinjaError> {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            Ok(strftime_utc(&fmt, secs))
        },
    );
    // Poolside / Unsloth Jinja uses Python str methods (`.strip()`, `.rstrip()`,
    // …). MiniJinja does not expose those on builtins — bridge the common ones.
    env.set_unknown_method_callback(hf_string_method_callback);
    // Tool-use templates serialize each tool's schema with `| tojson`. MiniJinja
    // ships that filter only with its `json` feature, which this crate does not
    // enable, so a tools render fails outright with "unknown filter" — not a
    // degraded prompt, no render at all. Provide it over `serde_json`, which is
    // already a dependency, and honour the `indent` argument HF templates pass.
    env.add_filter(
        "tojson",
        |v: Value, kwargs: minijinja::value::Kwargs| -> Result<String, JinjaError> {
            // `tojson(indent=2)` passes a keyword, which arrives as `Kwargs`
            // rather than positionally — taking it as `Option<usize>` makes
            // minijinja try to convert the whole kwargs map and the render dies.
            let indent: Option<usize> = kwargs.get("indent").ok();
            // The other options of transformers' `tojson`, with its defaults.
            let ensure_ascii: bool = kwargs.get("ensure_ascii").unwrap_or(false);
            let sort_keys: bool = kwargs.get("sort_keys").unwrap_or(false);
            let separators: Option<Vec<String>> = kwargs.get("separators").ok();
            kwargs.assert_all_used()?;
            let (item, key) = match separators.as_deref() {
                Some([item, key]) => (item.as_str(), key.as_str()),
                // Python drops the space at the end of a line.
                _ if indent.is_some() => (",", ": "),
                _ => (", ", ": "),
            };
            let style = JsonStyle {
                item,
                key,
                indent,
                sort_keys,
            };
            let mut out = String::new();
            style.write(&to_json(&v)?, 0, &mut out);
            Ok(if ensure_ascii {
                escape_non_ascii(&out)
            } else {
                out
            })
        },
    );
    // `{{ x }}` and `x | string` are Python's `str(x)`: `['a', 'b']`, `True`.
    env.set_formatter(|out, state, value| match python_str(value)? {
        Some(text) => out.write_str(&text).map_err(JinjaError::from),
        None => minijinja::escape_formatter(out, state, value),
    });
    fn text(v: &Value) -> Result<String, JinjaError> {
        Ok(python_str(v)?.unwrap_or_else(|| v.to_string()))
    }
    env.add_filter("string", |v: Value| text(&v));
    // Gemma 4 writes `type | upper` of `["number", "null"]`.
    env.add_filter("upper", |v: Value| text(&v).map(|s| s.to_uppercase()));
    env.add_filter("lower", |v: Value| text(&v).map(|s| s.to_lowercase()));
    env.add_template_owned(TEMPLATE_NAME, source)
        .context("compiling chat template")?;
    Ok(env)
}

/// The JSON of a template value, with the keys in the order they were written.
fn to_json(v: &Value) -> Result<JsonValue, JinjaError> {
    // A wrapped dict has to be unwrapped first: `GettableValue` exists to
    // give templates a `.get()` method, and serializing the wrapper
    // yields `{}` — which renders a tools block listing no tools, the
    // exact silent-but-plausible failure this is all guarding against.
    match v.downcast_object_ref::<GettableValue>() {
        Some(g) => Ok(g.0.clone()),
        None => serde_json::to_value(v)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, format!("tojson: {e}"))),
    }
}

/// Python's `str()` of a value MiniJinja prints differently; `None` for the
/// rest (texts, integers, undefined).
fn python_str(v: &Value) -> Result<Option<String>, JinjaError> {
    use minijinja::value::ValueKind;
    Ok(match v.kind() {
        ValueKind::None | ValueKind::Bool | ValueKind::Seq | ValueKind::Map => {
            Some(python_repr(&to_json(v)?))
        }
        ValueKind::Number if !v.is_integer() => f64::try_from(v.clone()).ok().map(python_float),
        _ => None,
    })
}

/// Python's `repr()` of a float: `1e-05` and `1e+16`, plain digits between.
fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let text = format!("{x:e}");
    let (digits, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    match exponent.parse::<i32>().unwrap_or(0) {
        -4..16 => format!("{x:?}"),
        e if e < 0 => format!("{digits}e-{:02}", -e),
        e => format!("{digits}e+{e:02}"),
    }
}

fn python_number(n: &serde_json::Number) -> String {
    match n.as_f64() {
        Some(x) if n.is_f64() => python_float(x),
        _ => n.to_string(),
    }
}

/// How Python's `json.dumps` writes: the options a template can pass.
struct JsonStyle<'a> {
    item: &'a str,
    key: &'a str,
    indent: Option<usize>,
    sort_keys: bool,
}

impl JsonStyle<'_> {
    fn line(&self, depth: usize, out: &mut String) {
        if let Some(n) = self.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    }

    fn write(&self, v: &JsonValue, depth: usize, out: &mut String) {
        match v {
            JsonValue::Number(n) => out.push_str(&python_number(n)),
            JsonValue::Array(items) if !items.is_empty() => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(self.item);
                    }
                    self.line(depth + 1, out);
                    self.write(item, depth + 1, out);
                }
                self.line(depth, out);
                out.push(']');
            }
            JsonValue::Object(map) if !map.is_empty() => {
                let mut fields: Vec<_> = map.iter().collect();
                if self.sort_keys {
                    fields.sort_by_key(|(k, _)| k.as_str());
                }
                out.push('{');
                for (i, (k, v)) in fields.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(self.item);
                    }
                    self.line(depth + 1, out);
                    out.push_str(&JsonValue::from(k.as_str()).to_string());
                    out.push_str(self.key);
                    self.write(v, depth + 1, out);
                }
                self.line(depth, out);
                out.push('}');
            }
            // Texts, true, false, null, [] and {} are the same in both.
            v => out.push_str(&v.to_string()),
        }
    }
}

/// Python `json.dumps(ensure_ascii=True)`'s escaping: non-ASCII chars as
/// `\uXXXX` (UTF-16 surrogate pairs above the BMP). Only valid on JSON text,
/// where non-ASCII chars only occur inside strings.
fn escape_non_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

/// Python's `strftime` for the specifiers chat templates use, in UTC (this
/// crate has no time-zone database). Unknown specifiers are kept verbatim.
fn strftime_utc(fmt: &str, unix_secs: i64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    let days = unix_secs.div_euclid(86_400);
    let secs = unix_secs.rem_euclid(86_400);
    let (hour, minute, second) = (secs / 3600, secs % 3600 / 60, secs % 60);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy_mar = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy_mar + 2) / 153;
    let day = doy_mar - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    const CUM: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let yday = CUM[month as usize - 1] + day + i64::from(leap && month > 2);
    let weekday = (days + 3).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let month_name = MONTHS[month as usize - 1];
    let hour12 = if hour % 12 == 0 { 12 } else { hour % 12 };

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:>2}")),
            Some('j') => out.push_str(&format!("{yday:03}")),
            Some('B') => out.push_str(month_name),
            Some('b') | Some('h') => out.push_str(&month_name[..3]),
            Some('A') => out.push_str(DAYS[weekday]),
            Some('a') => out.push_str(&DAYS[weekday][..3]),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('I') => out.push_str(&format!("{hour12:02}")),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('p') => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Python string methods that HF chat templates call, bridged onto MiniJinja.
///
/// The set is driven by what real templates use, not by completeness. The
/// previous version rejected *every* call that had an argument, which meant
/// `startswith(prefix)`, `endswith`, `split(sep)` and `replace(a, b)` all
/// failed — Qwen3's template could not render at all, and the error named only
/// the first method it happened to hit.
fn hf_string_method_callback(
    _state: &State<'_, '_>,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, JinjaError> {
    // Dicts written in the template itself (DeepSeek-V4.1) have Python's methods
    // like those passed in, see `GettableValue`.
    if value.kind() == minijinja::value::ValueKind::Map {
        match (method, args) {
            ("get", [key]) | ("get", [key, _]) => {
                let found = value.get_item(key)?;
                return Ok(if found.is_undefined() {
                    args.get(1).cloned().unwrap_or(Value::from(()))
                } else {
                    found
                });
            }
            ("items" | "keys" | "values", []) => {
                let entries = value.try_iter()?.map(|k| {
                    Ok(match method {
                        "keys" => k,
                        "values" => value.get_item(&k)?,
                        _ => Value::from(vec![k.clone(), value.get_item(&k)?]),
                    })
                });
                let entries: Result<Vec<Value>, JinjaError> = entries.collect();
                return Ok(Value::from(entries?));
            }
            _ => {}
        }
    }
    let Some(s) = value.as_str() else {
        return Err(JinjaError::new(
            ErrorKind::UnknownMethod,
            format!("object has no method named {method}"),
        ));
    };

    let arg_str =
        |i: usize| -> Option<String> { args.get(i).and_then(|v| v.as_str()).map(str::to_owned) };
    let wrong_args = |want: &str| {
        JinjaError::new(
            ErrorKind::InvalidOperation,
            format!("{method}() expects {want}"),
        )
    };

    match method {
        // ── no arguments ──
        "strip" | "lstrip" | "rstrip" if args.is_empty() => Ok(Value::from(match method {
            "strip" => s.trim(),
            "lstrip" => s.trim_start(),
            _ => s.trim_end(),
        })),
        "lower" => Ok(Value::from(s.to_lowercase())),
        "upper" => Ok(Value::from(s.to_uppercase())),
        "title" => Ok(Value::from(title_case(s))),
        "capitalize" => {
            let mut chars = s.chars();
            Ok(Value::from(match chars.next() {
                Some(first) => {
                    first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
                }
                None => String::new(),
            }))
        }
        "splitlines" => Ok(Value::from(s.lines().map(Value::from).collect::<Vec<_>>())),

        // ── stripping a character set, as Python allows ──
        "strip" | "lstrip" | "rstrip" => {
            let chars: Vec<char> = arg_str(0)
                .ok_or_else(|| wrong_args("a string of characters"))?
                .chars()
                .collect();
            let trimmed = match method {
                "strip" => s.trim_matches(|c| chars.contains(&c)),
                "lstrip" => s.trim_start_matches(|c| chars.contains(&c)),
                _ => s.trim_end_matches(|c| chars.contains(&c)),
            };
            Ok(Value::from(trimmed))
        }

        // ── prefix / suffix tests ──
        //
        // Python accepts a tuple of candidates as well as a single string, and
        // templates do use that form, so both are handled.
        "startswith" | "endswith" => {
            let first = args.first().ok_or_else(|| wrong_args("a prefix"))?;
            let candidates: Vec<String> = match first.as_str() {
                Some(one) => vec![one.to_owned()],
                None => first
                    .try_iter()
                    .map_err(|_| wrong_args("a string or a sequence of strings"))?
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect(),
            };
            let hit = candidates.iter().any(|c| {
                if method == "startswith" {
                    s.starts_with(c.as_str())
                } else {
                    s.ends_with(c.as_str())
                }
            });
            Ok(Value::from(hit))
        }

        // ── splitting ──
        //
        // Bare `split()` splits on any whitespace run and drops empties, which
        // is Python's behaviour and *not* the same as splitting on " ".
        "split" | "rsplit" => {
            let sep = arg_str(0);
            let limit = args
                .get(1)
                .and_then(|v| v.as_i64())
                .filter(|n| *n >= 0)
                .map(|n| n as usize);
            let parts: Vec<Value> = match (&sep, limit) {
                (None, _) => s.split_whitespace().map(Value::from).collect(),
                (Some(sep), None) => s.split(sep.as_str()).map(Value::from).collect(),
                (Some(sep), Some(n)) if method == "split" => {
                    s.splitn(n + 1, sep.as_str()).map(Value::from).collect()
                }
                (Some(sep), Some(n)) => {
                    let mut v: Vec<Value> =
                        s.rsplitn(n + 1, sep.as_str()).map(Value::from).collect();
                    v.reverse();
                    v
                }
            };
            Ok(Value::from(parts))
        }

        "replace" => {
            let from = arg_str(0).ok_or_else(|| wrong_args("(old, new)"))?;
            let to = arg_str(1).ok_or_else(|| wrong_args("(old, new)"))?;
            let count = args.get(2).and_then(|v| v.as_i64()).filter(|n| *n >= 0);
            Ok(Value::from(match count {
                Some(n) => s.replacen(from.as_str(), &to, n as usize),
                None => s.replace(from.as_str(), &to),
            }))
        }

        "join" => {
            let items = args.first().ok_or_else(|| wrong_args("a sequence"))?;
            let parts: Vec<String> = items
                .try_iter()
                .map_err(|_| wrong_args("a sequence"))?
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                })
                .collect();
            Ok(Value::from(parts.join(s)))
        }

        "count" => {
            let needle = arg_str(0).ok_or_else(|| wrong_args("a substring"))?;
            Ok(Value::from(s.matches(needle.as_str()).count()))
        }
        // Python's `find` answers -1 rather than raising, and returns a *byte*
        // index here; templates use it as a containment test.
        "find" => {
            let needle = arg_str(0).ok_or_else(|| wrong_args("a substring"))?;
            Ok(Value::from(
                s.find(needle.as_str()).map(|i| i as i64).unwrap_or(-1),
            ))
        }

        other => Err(JinjaError::new(
            ErrorKind::UnknownMethod,
            format!("string has no method named {other} in this bridge"),
        )),
    }
}

/// Python's `str.title()`: capitalize each run of letters.
fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut start_of_word = true;
    for c in s.chars() {
        if c.is_alphabetic() {
            if start_of_word {
                out.extend(c.to_uppercase());
            } else {
                out.extend(c.to_lowercase());
            }
            start_of_word = false;
        } else {
            out.push(c);
            start_of_word = true;
        }
    }
    out
}

impl ChatTemplate {
    /// Compile a chat template from a raw Jinja string.
    pub fn from_source(src: impl Into<String>) -> Result<Self> {
        let source_text: String = src.into();
        let env = build_env(source_text.clone())?;
        Ok(Self {
            env,
            source_text,
            source_kind: ChatTemplateSource::Inline,
            bos_token: None,
            eos_token: None,
        })
    }

    /// Override BOS/EOS strings (passed to the template as `bos_token` /
    /// `eos_token` Jinja variables).
    pub fn with_tokens(mut self, bos: Option<String>, eos: Option<String>) -> Self {
        self.bos_token = bos;
        self.eos_token = eos;
        self
    }

    /// Load template + BOS/EOS from a GGUF file. Reads
    /// `tokenizer.chat_template` first, then `tokenizer.ggml.chat_template`.
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let raw = GgufFile::from_path(path).with_context(|| format!("opening GGUF {path:?}"))?;
        Self::from_gguf_file(&raw)
    }

    /// Same as [`from_gguf`](Self::from_gguf), but reuses an already-parsed file.
    pub fn from_gguf_file(raw: &GgufFile) -> Result<Self> {
        let (key, src) = pick_chat_template_meta(raw).ok_or_else(|| {
            anyhow!("no tokenizer.chat_template or tokenizer.ggml.chat_template in GGUF metadata")
        })?;
        let env = build_env(src.clone())?;
        let bos = resolve_special_token(raw, "tokenizer.ggml.bos_token_id");
        let eos = resolve_special_token(raw, "tokenizer.ggml.eos_token_id");
        Ok(Self {
            env,
            source_text: src,
            source_kind: ChatTemplateSource::GgufMetadata(key.to_owned()),
            bos_token: bos,
            eos_token: eos,
        })
    }

    pub fn source_text(&self) -> &str {
        &self.source_text
    }

    pub fn source_kind(&self) -> &ChatTemplateSource {
        &self.source_kind
    }

    pub fn bos_token(&self) -> Option<&str> {
        self.bos_token.as_deref()
    }

    pub fn eos_token(&self) -> Option<&str> {
        self.eos_token.as_deref()
    }

    /// Render the template with the given messages.
    ///
    /// The template sees Jinja variables: `messages` (list of
    /// `{role, content}` maps), `add_generation_prompt` (bool), and
    /// `bos_token` / `eos_token` strings (empty if unknown).
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        self.render_with_options(
            messages,
            ChatRenderOptions {
                add_generation_prompt,
                ..ChatRenderOptions::default()
            },
        )
    }

    /// Render with extra template knobs (`enable_thinking`, …).
    pub fn render_with_options(
        &self,
        messages: &[ChatMessage],
        opts: ChatRenderOptions,
    ) -> Result<String> {
        let msgs: Vec<JsonValue> = messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();
        self.render_json_with_options(&msgs, opts)
    }

    /// Render from raw JSON messages, for fields [`ChatMessage`] does not carry.
    ///
    /// Tool-use templates read more than `role` and `content`: an assistant turn
    /// is rendered with its `tool_calls`, and a `tool` turn with the result it
    /// carries. Without those a multi-turn tool conversation loses the model's own
    /// call from its history — it is told a result arrived for a call it has no
    /// record of making, and typically calls the same tool again.
    ///
    /// Taking JSON keeps that open-ended: a caller passes whatever keys its
    /// template reads (`tool_call_id`, `name`, …) without every consumer of
    /// `ChatMessage` having to grow a field.
    pub fn render_json_with_options(
        &self,
        messages: &[JsonValue],
        opts: ChatRenderOptions,
    ) -> Result<String> {
        let msgs: Vec<Value> = messages
            .iter()
            .cloned()
            .map(GettableValue::from_json)
            .collect();
        // `tools` is passed as `none` when empty rather than as an empty list:
        // templates test `{% if tools %}`, and some then iterate assuming at
        // least one entry, so an empty list can render an empty tool block.
        let tools = if opts.tools.is_empty() {
            Value::from(())
        } else {
            // Through `GettableValue`, same as messages: tool-use templates call
            // `.get("function")` / `.get("parameters", {})` on these dicts, and a
            // plain serde map has no `get` method — the render fails outright
            // rather than degrading, so the wrapper is required, not cosmetic.
            Value::from(
                opts.tools
                    .iter()
                    .cloned()
                    .map(GettableValue::from_json)
                    .collect::<Vec<_>>(),
            )
        };
        let extra: std::collections::BTreeMap<String, Value> = opts
            .extra
            .into_iter()
            .map(|(k, v)| (k, GettableValue::from_json(v)))
            .collect();
        let ctx = minijinja::context! {
            ..Value::from(extra),
            ..minijinja::context! {
                messages => Value::from(msgs),
                add_generation_prompt => opts.add_generation_prompt,
                enable_thinking => opts.enable_thinking,
                tools => tools,
                bos_token => self.bos_token.clone().unwrap_or_default(),
                eos_token => self.eos_token.clone().unwrap_or_default(),
            }
        };
        let tmpl = self
            .env
            .get_template(TEMPLATE_NAME)
            .expect("template registered in build_env");
        tmpl.render(ctx).context("rendering chat template")
    }
}

fn pick_chat_template_meta(raw: &GgufFile) -> Option<(&'static str, String)> {
    for key in ["tokenizer.chat_template", "tokenizer.ggml.chat_template"] {
        if let Some(MetaValue::String(s)) = raw.metadata.get(key) {
            return Some((key, s.clone()));
        }
    }
    None
}

fn resolve_special_token(raw: &GgufFile, id_key: &str) -> Option<String> {
    let id = raw.metadata.get(id_key).and_then(MetaValue::as_u32)? as usize;
    let toks = raw.metadata.get("tokenizer.ggml.tokens")?;
    let MetaValue::Array(arr) = toks else {
        return None;
    };
    match arr.get(id)? {
        MetaValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal Qwen / ChatML-style template — same shape as Qwen3's, simplified
    // enough that test failures point at our rendering plumbing not at
    // upstream Jinja quirks. Whitespace-trim markers are intentionally
    // avoided so the literal `\n` inside the template survives.
    const QWEN_TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    // Minimal Llama-3-style template using bos_token + headers.
    const LLAMA3_TEMPLATE: &str = "{% for m in messages %}{% if loop.first %}{{ bos_token }}{% endif %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";

    // Minimal Gemma-style template.
    const GEMMA_TEMPLATE: &str = "{% for m in messages %}{% set role = 'user' if m.role == 'system' else m.role %}<start_of_turn>{{ role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}";

    fn sample_conv() -> Vec<ChatMessage> {
        vec![ChatMessage::system("be concise"), ChatMessage::user("hi")]
    }

    #[test]
    fn qwen_template_renders_with_generation_prompt() {
        let t = ChatTemplate::from_source(QWEN_TEMPLATE).unwrap();
        let out = t.render(&sample_conv(), true).unwrap();
        let expected = "<|im_start|>system\nbe concise<|im_end|>\n\
                        <|im_start|>user\nhi<|im_end|>\n\
                        <|im_start|>assistant\n";
        assert_eq!(out, expected);
    }

    #[test]
    fn hf_generation_tags_render_their_body_as_is() {
        // LFM2's shape: the assistant's content inside the tags, whitespace
        // control on both. The same template without them is the reference.
        let tagged = "{% for m in messages %}<|im_start|>{{ m.role }}\n\
                      {%- if m.role == 'assistant' -%}{%- generation -%}\n{{ m.content }}\
                      {%- endgeneration -%}{% else %}\n{{ m.content }}{% endif %}<|im_end|>\n\
                      {% endfor %}";
        let plain = "{% for m in messages %}<|im_start|>{{ m.role }}\n\
                     {%- if m.role == 'assistant' -%}{%- if true -%}\n{{ m.content }}\
                     {%- endif -%}{% else %}\n{{ m.content }}{% endif %}<|im_end|>\n\
                     {% endfor %}";
        let conv = vec![ChatMessage::user("hi"), ChatMessage::assistant("hello")];
        let a = ChatTemplate::from_source(tagged).unwrap();
        let b = ChatTemplate::from_source(plain).unwrap();
        assert_eq!(
            a.render(&conv, false).unwrap(),
            b.render(&conv, false).unwrap()
        );
        assert!(a.render(&conv, false).unwrap().contains("hello"));
        // A tag that only looks alike is left alone.
        assert_eq!(
            hf_generation_blocks("{% set generation_done = 1 %}{%- endgeneration +%}"),
            "{% set generation_done = 1 %}{%- endif +%}"
        );
    }

    #[test]
    fn qwen_template_omits_generation_prompt_when_disabled() {
        let t = ChatTemplate::from_source(QWEN_TEMPLATE).unwrap();
        let out = t.render(&sample_conv(), false).unwrap();
        assert!(out.ends_with("<|im_end|>\n"));
        assert!(!out.contains("<|im_start|>assistant\n"));
    }

    #[test]
    fn llama3_template_uses_bos_token() {
        let t = ChatTemplate::from_source(LLAMA3_TEMPLATE)
            .unwrap()
            .with_tokens(Some("<|begin_of_text|>".into()), Some("<|eot_id|>".into()));
        let out = t.render(&sample_conv(), true).unwrap();
        let expected = "<|begin_of_text|>\
                        <|start_header_id|>system<|end_header_id|>\n\nbe concise<|eot_id|>\
                        <|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>\
                        <|start_header_id|>assistant<|end_header_id|>\n\n";
        assert_eq!(out, expected);
        assert_eq!(t.bos_token(), Some("<|begin_of_text|>"));
        assert_eq!(t.eos_token(), Some("<|eot_id|>"));
    }

    #[test]
    fn gemma_template_rewrites_system_to_user() {
        let t = ChatTemplate::from_source(GEMMA_TEMPLATE).unwrap();
        let out = t.render(&sample_conv(), true).unwrap();
        let expected = "<start_of_turn>user\nbe concise<end_of_turn>\n\
                        <start_of_turn>user\nhi<end_of_turn>\n\
                        <start_of_turn>model\n";
        assert_eq!(out, expected);
    }

    #[test]
    fn dict_get_method_works_like_hf_templates() {
        const TEMPLATE: &str =
            "{% for m in messages %}{{ m.get('role') }}:{{ m.get('content') }};{% endfor %}";
        let t = ChatTemplate::from_source(TEMPLATE).unwrap();
        let out = t
            .render(
                &[ChatMessage::user("hi"), ChatMessage::assistant("yo")],
                false,
            )
            .unwrap();
        assert_eq!(out, "user:hi;assistant:yo;");
    }

    #[test]
    fn enable_thinking_is_visible_to_template() {
        const TEMPLATE: &str = "{% if enable_thinking %}think{% else %}plain{% endif %}";
        let t = ChatTemplate::from_source(TEMPLATE).unwrap();
        let on = t
            .render_with_options(&[], ChatRenderOptions::gemma4_thinking(false))
            .unwrap();
        let off = t.render(&[], false).unwrap();
        assert_eq!(on, "think");
        assert_eq!(off, "plain");
    }

    #[test]
    fn raise_exception_propagates_as_error() {
        let t = ChatTemplate::from_source("{{ raise_exception('nope') }}").unwrap();
        let err = t.render(&[], false).unwrap_err();
        assert!(format!("{err:#}").contains("nope"));
    }

    #[test]
    fn python_string_strip_methods_work() {
        const TEMPLATE: &str =
            "{% set s = '  hi  ' %}{{ s.strip() }}|{{ s.lstrip() }}|{{ s.rstrip() }}";
        let t = ChatTemplate::from_source(TEMPLATE).unwrap();
        let out = t.render(&[], false).unwrap();
        assert_eq!(out, "hi|hi  |  hi");
    }

    /// Builds a minimal GGUF in a temp file with a chat_template + token
    /// table, then verifies BOS/EOS resolve and rendering works.
    #[test]
    fn from_gguf_reads_template_and_special_tokens() {
        // We build a v3 GGUF with three metadata keys:
        //   tokenizer.chat_template      (String)
        //   tokenizer.ggml.tokens        (Array of String)
        //   tokenizer.ggml.bos_token_id  (U32)
        //   tokenizer.ggml.eos_token_id  (U32)
        // and one tiny f32 tensor so the file passes the loader.
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&rlx_gguf::GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv count

        let write_string_kv = |buf: &mut Vec<u8>, k: &str, v: &str| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        };
        let write_u32_kv = |buf: &mut Vec<u8>, k: &str, v: u32| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let write_string_array_kv = |buf: &mut Vec<u8>, k: &str, items: &[&str]| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            // type = Array(9)
            buf.extend_from_slice(&9u32.to_le_bytes());
            // element type = String(8)
            buf.extend_from_slice(&8u32.to_le_bytes());
            // length (u64)
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
        };

        write_string_kv(&mut buf, "tokenizer.chat_template", QWEN_TEMPLATE);
        write_string_array_kv(
            &mut buf,
            "tokenizer.ggml.tokens",
            &["<pad>", "<bos>", "<eos>", "hi"],
        );
        write_u32_kv(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        write_u32_kv(&mut buf, "tokenizer.ggml.eos_token_id", 2);

        // tiny f32 tensor
        let name = "w";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&(rlx_gguf::GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf
            .len()
            .is_multiple_of(rlx_gguf::DEFAULT_ALIGNMENT as usize)
        {
            buf.push(0);
        }
        for _ in 0..4 {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let path = std::env::temp_dir().join("rlx_chat_template_from_gguf.gguf");
        std::fs::write(&path, &buf).unwrap();

        let t = ChatTemplate::from_gguf(&path).expect("from_gguf");
        assert_eq!(t.bos_token(), Some("<bos>"));
        assert_eq!(t.eos_token(), Some("<eos>"));
        let out = t.render(&sample_conv(), true).unwrap();
        assert!(out.contains("<|im_start|>assistant\n"));
        match t.source_kind() {
            ChatTemplateSource::GgufMetadata(k) => assert_eq!(k, "tokenizer.chat_template"),
            other => panic!("unexpected source: {other:?}"),
        }
        std::fs::remove_file(&path).ok();
    }

    /// Render a template against one user turn.
    fn render(source: &str) -> String {
        ChatTemplate::from_source(source)
            .expect("compiles")
            .render(&[ChatMessage::user("hi")], false)
            .expect("renders")
    }

    #[test]
    fn string_methods_take_arguments() {
        // The bridge used to reject *every* call with an argument, so
        // `startswith`, `endswith`, `split` and `replace` all failed and Qwen3's
        // template could not render at all. The error named only whichever one
        // the template reached first, which made it look like a single missing
        // method.
        //
        // Booleans print as Python's `True` / `False` (minijinja ≥ 2.24), the
        // way transformers' Jinja2 renders these templates.
        let cases = [
            (r#"{{ "hello world".startswith("hello") }}"#, "True"),
            (r#"{{ "hello world".startswith("nope") }}"#, "False"),
            (r#"{{ "a.txt".endswith(".txt") }}"#, "True"),
            // Python accepts a tuple of candidates, and templates use that form.
            (r#"{{ "a.md".endswith([".txt", ".md"]) }}"#, "True"),
            (r#"{{ "a.rs".endswith([".txt", ".md"]) }}"#, "False"),
            (r#"{{ "a,b,c".split(",") | join("|") }}"#, "a|b|c"),
            (r#"{{ "a,b,c".split(",", 1) | join("|") }}"#, "a|b,c"),
            (r#"{{ "a b  c".split() | length }}"#, "3"),
            (r#"{{ "aXbXc".replace("X", "-") }}"#, "a-b-c"),
            (r#"{{ "aXbXc".replace("X", "-", 1) }}"#, "a-bXc"),
            (r#"{{ "-".join(["a", "b"]) }}"#, "a-b"),
            (r#"{{ "xxhixx".strip("x") }}"#, "hi"),
            (r#"{{ "abcabc".count("bc") }}"#, "2"),
            (r#"{{ "abc".find("c") }}"#, "2"),
            (r#"{{ "abc".find("z") }}"#, "-1"),
        ];
        for (source, want) in cases {
            assert_eq!(render(source), want, "rendering {source}");
        }
    }

    #[test]
    fn whitespace_around_blocks_is_that_of_transformers() {
        // Expected values from jinja2 with trim_blocks and lstrip_blocks.
        for (source, want) in [
            ("a\n  {% if true %}\n  b\n  {% endif %}\nc", "a\n  b\nc"),
            ("{{ '%}' }}\n{% set x = '%}' %}\n{{ x }}\n", "%}\n%}"),
            ("a {# note's #}\nb {%- if true %}\n\nc{% endif %}", "a b\nc"),
            ("a\n  {%+ if true %}\nb{% endif %}", "a\n  b"),
        ] {
            assert_eq!(render(source), want, "rendering {source:?}");
        }
    }

    #[test]
    fn dicts_of_the_template_have_python_dict_methods() {
        let set = "{% set d = {'a': 1, 'b': none} %}";
        for (source, want) in [
            ("{{ d.get('a') }}", "1"),
            ("{{ d.get('x') is none }}", "True"),
            ("{{ d.get('x', 7) }}", "7"),
            ("{{ d.get('b', 7) is none }}", "True"),
            ("{{ d.keys() | join(',') }}", "a,b"),
            (
                "{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}",
                "a=1;b=None;",
            ),
            ("{% for v in {'q': 3}.values() %}{{ v }}{% endfor %}", "3"),
        ] {
            assert_eq!(
                render(&format!("{set}{source}")),
                want,
                "rendering {source}"
            );
        }
    }

    #[test]
    fn none_is_not_iterable() {
        // Without tools, templates see `tools = none`, and Nemotron's guard with this test.
        for (source, want) in [
            (
                "{% if tools is iterable and tools | length > 0 %}y{% else %}n{% endif %}",
                "n",
            ),
            ("{% if messages is iterable %}y{% else %}n{% endif %}", "y"),
            ("{% if 'ab' is iterable %}y{% else %}n{% endif %}", "y"),
            ("{% if {'a': 1} is iterable %}y{% else %}n{% endif %}", "y"),
            ("{% if 3 is iterable %}y{% else %}n{% endif %}", "n"),
            ("{% if missing is iterable %}y{% else %}n{% endif %}", "y"),
        ] {
            assert_eq!(render(source), want, "rendering {source}");
        }
    }

    #[test]
    fn no_argument_string_methods_still_work() {
        for (source, want) in [
            (r#"{{ "  hi  ".strip() }}"#, "hi"),
            (r#"{{ "  hi".lstrip() + "!" }}"#, "hi!"),
            (r#"{{ "hi  ".rstrip() + "!" }}"#, "hi!"),
            (r#"{{ "Hi".lower() }}"#, "hi"),
            (r#"{{ "hi".upper() }}"#, "HI"),
            (r#"{{ "hello world".title() }}"#, "Hello World"),
            (r#"{{ "hELLO".capitalize() }}"#, "Hello"),
        ] {
            assert_eq!(render(source), want, "rendering {source}");
        }
    }

    #[test]
    fn split_with_no_separator_collapses_whitespace() {
        // Python's bare `split()` splits on runs of whitespace and drops the
        // empties; splitting on a literal " " does not, and templates rely on
        // the difference.
        assert_eq!(render(r#"{{ "  a   b ".split() | length }}"#), "2");
        // `['', '', 'a', '', '', 'b', '']` — the empties are the point.
        assert_eq!(render(r#"{{ "  a   b ".split(" ") | length }}"#), "7");
    }

    #[test]
    fn an_unknown_string_method_still_reports_its_name() {
        let err = ChatTemplate::from_source(r#"{{ "x".partition("y") }}"#)
            .expect("compiles")
            .render(&[ChatMessage::user("hi")], false)
            .expect_err("partition is not bridged");
        assert!(
            format!("{err:#}").contains("partition"),
            "the error should name the method: {err:#}"
        );
    }

    #[test]
    fn a_qwen_shaped_template_renders() {
        // The shape that failed: a `startswith` guard over the message content,
        // which is how Qwen3 decides whether a system turn is already present.
        let source = "\
{%- for m in messages %}\
{%- if m['role'] == 'system' and not m['content'].startswith('<|') %}\
<|im_start|>system\n{{ m['content'] }}<|im_end|>\n\
{%- else %}\
<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n\
{%- endif %}\
{%- endfor %}";
        let out = ChatTemplate::from_source(source)
            .expect("compiles")
            .render(
                &[ChatMessage::system("Be brief."), ChatMessage::user("hi")],
                false,
            )
            .expect("renders");
        assert!(out.contains("<|im_start|>system\nBe brief."), "{out}");
        assert!(out.contains("<|im_start|>user\nhi"), "{out}");
    }

    #[test]
    fn wrapped_messages_are_truthy_and_iterable() {
        // Qwen3.5's tool-result turn: the opener only renders when the previous
        // message tests true, and tool-call arguments are iterated by key.
        let source = "\
{%- for m in messages %}\
{%- if m.role == 'tool' %}\
{%- if loop.previtem and loop.previtem.role != 'tool' %}<|im_start|>user{% endif %}\
\n<tool_response>{{ m.content }}</tool_response>\
{%- else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}\
{%- if m.args %}{% for k in m.args %}<{{ k }}={{ m.args[k] }}>{% endfor %}{% endif %}\
{%- endfor %}";
        let out = ChatTemplate::from_source(source)
            .expect("compiles")
            .render_json_with_options(
                &[
                    serde_json::json!({"role": "assistant", "content": "", "args": {"q": "x"}}),
                    serde_json::json!({"role": "tool", "content": "ok"}),
                ],
                ChatRenderOptions::default(),
            )
            .expect("renders");
        // The newline after `endif` goes away, as in transformers.
        assert!(out.contains("<|im_start|>user<tool_response>ok"), "{out}");
        assert!(out.contains("<q=x>"), "{out}");
    }

    fn render_one(source: &str, message: serde_json::Value) -> String {
        ChatTemplate::from_source(source)
            .expect("compiles")
            .render_json_with_options(&[message], ChatRenderOptions::default())
            .expect("renders")
    }

    #[test]
    fn wrapped_dicts_have_python_dict_methods() {
        // d1 / LFM2: `for arg_name, arg_value in func_args.items()`.
        let msg = serde_json::json!({"role": "assistant", "args": {"city": "Paris", "n": 2}});
        let m = "messages[0].args";
        let items = format!("{{% for k, v in {m}.items() %}}{{{{k}}}}={{{{v}}}};{{% endfor %}}");
        assert_eq!(render_one(&items, msg.clone()), "city=Paris;n=2;");
        let keys = format!("{{{{ {m}.keys()|join(',') }}}}");
        assert_eq!(render_one(&keys, msg.clone()), "city,n");
        let values = format!("{{{{ {m}.values()|join(',') }}}}");
        assert_eq!(render_one(&values, msg), "Paris,2");
    }

    #[test]
    fn printing_a_dict_matches_python_str() {
        let msg = serde_json::json!({"role": "assistant",
            "args": {"city": "Paris", "ok": true, "none": null, "tags": ["a", "it's"]}});
        assert_eq!(
            render_one("{{ messages[0].args }}", msg),
            r#"{'city': 'Paris', 'ok': True, 'none': None, 'tags': ['a', "it's"]}"#
        );
    }

    #[test]
    fn strftime_now_and_loop_controls_are_available() {
        let msg = serde_json::json!({"role": "user", "content": "hi"});
        let date = render_one("{{ strftime_now('%Y-%m-%d') }}", msg.clone());
        assert_eq!(date.len(), 10, "{date}");
        let out = render_one(
            "{% for m in messages %}{% if true %}{% break %}{% endif %}x{% endfor %}y",
            msg,
        );
        assert_eq!(out, "y");
    }

    #[test]
    fn strftime_utc_known_dates() {
        // 2024-02-29 13:05:09 UTC, a Thursday (leap day).
        let t = 1_709_211_909;
        assert_eq!(strftime_utc("%d %b %Y", t), "29 Feb 2024");
        assert_eq!(
            strftime_utc("%A %B %e, %y %j", t),
            "Thursday February 29, 24 060"
        );
        assert_eq!(strftime_utc("%H:%M:%S %I%p %%", t), "13:05:09 01PM %");
        assert_eq!(strftime_utc("%Y-%m-%d %a", 0), "1970-01-01 Thu");
        assert_eq!(strftime_utc("%Y-%m-%d", 951_782_400), "2000-02-29");
    }

    /// Expected texts from jinja2 with transformers' `tojson`.
    #[test]
    fn json_and_str_are_pythons() {
        let msg = r#"{"role": "user", "z": 1, "a": {"y": [true, null, 1.0], "b": "é'\""},
                      "e": [], "o": {}, "f": 1e-5, "g": 1e16, "l": ["x", "y"]}"#;
        let msg: serde_json::Value = serde_json::from_str(msg).unwrap();
        for (source, want) in [
            (
                "{{ m.a | tojson }}",
                r#"{"y": [true, null, 1.0], "b": "é'\""}"#,
            ),
            (
                "{{ [m.a, m.z] | tojson }}",
                r#"[{"y": [true, null, 1.0], "b": "é'\""}, 1]"#,
            ),
            (
                "{{ {'z': m.l, 'a': m.o} | tojson }}",
                r#"{"z": ["x", "y"], "a": {}}"#,
            ),
            ("{{ m.l | tojson(indent=2) }}", "[\n  \"x\",\n  \"y\"\n]"),
            (
                "{{ m.a | tojson(separators=(',', ':')) }}",
                r#"{"y":[true,null,1.0],"b":"é'\""}"#,
            ),
            (
                "{{ m.a | tojson(sort_keys=true) }}",
                r#"{"b": "é'\"", "y": [true, null, 1.0]}"#,
            ),
            ("{{ [m.f, m.g] | tojson }}", "[1e-05, 1e+16]"),
            (
                "{{ m.l }} {{ m.a }}",
                r#"['x', 'y'] {'y': [True, None, 1.0], 'b': 'é\'"'}"#,
            ),
            (
                "{{ m.l | string }}{{ true }}{{ none }}{{ m.f }}",
                "['x', 'y']TrueNone1e-05",
            ),
            (
                "{{ m.nothing }}{{ m.role | string }}{{ m.z | string }}",
                "user1",
            ),
            (
                "{{ m.l | upper }}{{ 'Ab' | upper }}{{ 'Ab' | lower }}",
                "['X', 'Y']ABab",
            ),
            ("{% for k in m.a %}{{ k }}{% endfor %}", "yb"),
        ] {
            let source = format!("{{% set m = messages[0] %}}{source}");
            assert_eq!(render_one(&source, msg.clone()), want, "{source}");
        }
    }
}
