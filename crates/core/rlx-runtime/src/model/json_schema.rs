// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A JSON Schema subset as a decoding constraint: like
//! [`JsonPrefix`](super::json_prefix::JsonPrefix), fed a character at a time,
//! but keeping to the values the schema admits. Every prefix it accepts can
//! still be completed to an admitted value, so constrained decoding never
//! writes itself into a corner.
//!
//! It admits a subset of the schema's valid documents, never an invalid one:
//! objects are closed (only the listed `properties`; keys without escapes),
//! an `enum` or `const` string escapes only what JSON needs escaped, and numbers with bounds are written without an exponent.
//!
//! Keywords: `type` (one or a list), `properties`, `required`,
//! `additionalProperties` (read as `false`), `items`, `minItems`, `maxItems`,
//! `enum`, `const` (strings, numbers, booleans, null), `minimum`, `maximum`,
//! `minLength`, `maxLength`, `anyOf` / `oneOf` over different JSON types.
//! Annotations (`title`, `description`, `default`, `examples`, `format`, …)
//! are read past. Any other keyword is an error, not silently ignored.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Map, Value};

use super::json_prefix::{JsonPrefix, is_space};

type NodeId = usize;

/// Keywords that say nothing about which values are valid.
const ANNOTATIONS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "format",
    "$schema",
    "$id",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// Most whitespace in a row outside strings: a model that would pad
/// forever ends instead. The whitespace either side of a `,` or `:` is one
/// run, so a model cannot keep padding around commas when it cannot end.
const MAX_WHITESPACE: u8 = 32;

#[derive(Debug, Clone)]
enum Node {
    /// Any JSON value.
    Any,
    /// Any JSON object (no `properties` listed).
    AnyObject,
    /// The listed properties only, `required` of them at least; with
    /// `ordered` (`x-order`), written in the listed order.
    Object {
        props: Vec<(String, NodeId)>,
        required: Vec<bool>,
        ordered: bool,
    },
    Array {
        items: NodeId,
        min: usize,
        max: Option<usize>,
    },
    Str {
        values: Option<Vec<String>>,
        min: usize,
        max: Option<usize>,
    },
    /// `values`: the admitted numbers as JSON text.
    Num {
        integer: bool,
        min: f64,
        max: f64,
        values: Option<Vec<String>>,
    },
    Bool {
        t: bool,
        f: bool,
    },
    Null,
    /// Alternatives of different JSON types, told apart by the first
    /// character.
    Union(Vec<NodeId>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Object,
    Array,
    Str,
    Num,
    Bool,
    Null,
}

/// A compiled schema: check whole values against it ([`JsonSchema::check`]),
/// or constrain decoding with [`JsonSchema::prefix`]. Cheap to clone.
#[derive(Debug, Clone)]
pub struct JsonSchema(Arc<Compiled>);

#[derive(Debug)]
struct Compiled {
    nodes: Vec<Node>,
    root: NodeId,
}

impl JsonSchema {
    /// Any one JSON value (`response_format: "json"`).
    pub fn any() -> Self {
        Self(Arc::new(Compiled {
            nodes: vec![Node::Any],
            root: 0,
        }))
    }

    pub fn compile(schema: &Value) -> Result<Self> {
        let mut nodes = Vec::new();
        let root = compile_node(&mut nodes, schema, "$")?;
        Ok(Self(Arc::new(Compiled { nodes, root })))
    }

    /// A fresh prefix: nothing read yet.
    pub fn prefix(&self) -> SchemaPrefix {
        SchemaPrefix {
            schema: self.clone(),
            stack: Vec::new(),
            at: At::Value(self.0.root),
            whitespace: 0,
        }
    }

    /// Whether `value` is one the schema admits (objects closed, as in
    /// decoding); the first mismatch, with its path, if not.
    pub fn check(&self, value: &Value) -> std::result::Result<(), String> {
        self.check_node(self.0.root, value, "$")
    }

    fn node(&self, id: NodeId) -> &Node {
        &self.0.nodes[id]
    }

    fn check_node(&self, id: NodeId, v: &Value, path: &str) -> std::result::Result<(), String> {
        let fail = |what: &str| Err(format!("{path}: {what}"));
        match self.node(id) {
            Node::Any => Ok(()),
            Node::AnyObject if v.is_object() => Ok(()),
            Node::AnyObject => fail("expected an object"),
            Node::Object {
                props, required, ..
            } => {
                let Some(o) = v.as_object() else {
                    return fail("expected an object");
                };
                for key in o.keys() {
                    if !props.iter().any(|(name, _)| name == key) {
                        return fail(&format!("unexpected property `{key}`"));
                    }
                }
                for (i, (name, child)) in props.iter().enumerate() {
                    match o.get(name) {
                        Some(x) => self.check_node(*child, x, &format!("{path}.{name}"))?,
                        None if required[i] => {
                            return fail(&format!("missing required property `{name}`"));
                        }
                        None => {}
                    }
                }
                Ok(())
            }
            Node::Array { items, min, max } => {
                let Some(a) = v.as_array() else {
                    return fail("expected an array");
                };
                if a.len() < *min || max.is_some_and(|m| a.len() > m) {
                    return fail(&format!("{} items, outside {}", a.len(), range(*min, *max)));
                }
                for (i, x) in a.iter().enumerate() {
                    self.check_node(*items, x, &format!("{path}[{i}]"))?;
                }
                Ok(())
            }
            Node::Str { values, min, max } => {
                let Some(s) = v.as_str() else {
                    return fail("expected a string");
                };
                if let Some(values) = values
                    && !values.iter().any(|x| x == s)
                {
                    return fail(&format!("`{s}` is not one of {values:?}"));
                }
                let n = s.chars().count();
                if n < *min || max.is_some_and(|m| n > m) {
                    return fail(&format!("{n} characters, outside {}", range(*min, *max)));
                }
                Ok(())
            }
            Node::Num {
                integer,
                min,
                max,
                values,
            } => {
                let Some(x) = v.as_f64() else {
                    return fail("expected a number");
                };
                if *integer && x.fract() != 0.0 {
                    return fail(&format!("{x} is not an integer"));
                }
                if let Some(values) = values
                    && !values.iter().any(|t| t.parse::<f64>().ok() == Some(x))
                {
                    return fail(&format!("{x} is not one of {values:?}"));
                }
                if x < *min || x > *max {
                    return fail(&format!("{x} is outside [{min}, {max}]"));
                }
                Ok(())
            }
            Node::Bool { t, f } => match v.as_bool() {
                Some(true) if *t => Ok(()),
                Some(false) if *f => Ok(()),
                Some(b) => fail(&format!("{b} is not admitted")),
                None => fail("expected a boolean"),
            },
            Node::Null if v.is_null() => Ok(()),
            Node::Null => fail("expected null"),
            Node::Union(alts) => {
                let kind = value_kind(v);
                match alts.iter().find(|&&a| self.kind(a) == Some(kind)) {
                    Some(&a) => self.check_node(a, v, path),
                    None => fail("of a type no alternative admits"),
                }
            }
        }
    }

    /// The JSON type a node's values are (none for [`Node::Any`] and
    /// [`Node::Union`]).
    fn kind(&self, id: NodeId) -> Option<Kind> {
        Some(match self.node(id) {
            Node::AnyObject | Node::Object { .. } => Kind::Object,
            Node::Array { .. } => Kind::Array,
            Node::Str { .. } => Kind::Str,
            Node::Num { .. } => Kind::Num,
            Node::Bool { .. } => Kind::Bool,
            Node::Null => Kind::Null,
            Node::Any | Node::Union(_) => return None,
        })
    }
}

fn range(min: usize, max: Option<usize>) -> String {
    match max {
        Some(m) => format!("[{min}, {m}]"),
        None => format!("[{min}, …)"),
    }
}

fn value_kind(v: &Value) -> Kind {
    match v {
        Value::Object(_) => Kind::Object,
        Value::Array(_) => Kind::Array,
        Value::String(_) => Kind::Str,
        Value::Number(_) => Kind::Num,
        Value::Bool(_) => Kind::Bool,
        Value::Null => Kind::Null,
    }
}

fn push(nodes: &mut Vec<Node>, node: Node) -> NodeId {
    nodes.push(node);
    nodes.len() - 1
}

fn compile_node(nodes: &mut Vec<Node>, schema: &Value, path: &str) -> Result<NodeId> {
    let o = match schema {
        Value::Bool(true) => return Ok(push(nodes, Node::Any)),
        Value::Bool(false) => bail!("{path}: the schema `false` admits no value"),
        Value::Object(o) => o,
        _ => bail!("{path}: a schema is an object or a boolean"),
    };
    const KNOWN: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "enum",
        "const",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "anyOf",
        "oneOf",
        "x-order",
    ];
    for key in o.keys() {
        if !KNOWN.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
            bail!("{path}: the keyword `{key}` is not supported");
        }
    }
    if let Some(c) = o.get("const") {
        return compile_values(nodes, std::slice::from_ref(c), path);
    }
    if let Some(e) = o.get("enum") {
        let values = e
            .as_array()
            .ok_or_else(|| anyhow!("{path}: `enum` is a list"))?;
        return compile_values(nodes, values, path);
    }
    if let Some(alts) = o.get("anyOf").or_else(|| o.get("oneOf")) {
        let alts = alts
            .as_array()
            .ok_or_else(|| anyhow!("{path}: `anyOf` / `oneOf` is a list"))?;
        let ids = alts
            .iter()
            .enumerate()
            .map(|(i, a)| compile_node(nodes, a, &format!("{path}/anyOf/{i}")))
            .collect::<Result<Vec<_>>>()?;
        return union(nodes, ids, path);
    }
    let types: Vec<&str> = match o.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(ts)) => ts
            .iter()
            .map(|t| {
                t.as_str()
                    .ok_or_else(|| anyhow!("{path}: `type` lists names"))
            })
            .collect::<Result<_>>()?,
        Some(_) => bail!("{path}: `type` is a name or a list of names"),
        None if o.contains_key("properties") => vec!["object"],
        None if o.contains_key("items") => vec!["array"],
        None => return Ok(push(nodes, Node::Any)),
    };
    // `integer` is a kind of `number`: listed with it, the looser wins.
    let both_numbers = types.contains(&"integer") && types.contains(&"number");
    let mut ids = Vec::new();
    for t in types {
        if both_numbers && t == "integer" {
            continue;
        }
        ids.push(compile_type(nodes, t, o, path)?);
    }
    union(nodes, ids, path)
}

fn compile_type(
    nodes: &mut Vec<Node>,
    t: &str,
    o: &Map<String, Value>,
    path: &str,
) -> Result<NodeId> {
    let count = |key: &str| -> Result<Option<usize>> {
        o.get(key)
            .map(|v| {
                v.as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| anyhow!("{path}: `{key}` is a non-negative integer"))
            })
            .transpose()
    };
    let bound = |key: &str| -> Result<Option<f64>> {
        o.get(key)
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| anyhow!("{path}: `{key}` is a number"))
            })
            .transpose()
    };
    let node = match t {
        "object" => match o.get("properties") {
            None => {
                if o.contains_key("required") {
                    bail!("{path}: `required` names properties `properties` must list");
                }
                Node::AnyObject
            }
            Some(p) => {
                let p = p
                    .as_object()
                    .ok_or_else(|| anyhow!("{path}: `properties` is an object"))?;
                // `x-order`: the properties written in this order (the rest
                // after them); else as listed.
                let order: Vec<&str> = match o.get("x-order") {
                    None => Vec::new(),
                    Some(Value::Array(a)) => a
                        .iter()
                        .map(|v| {
                            let n = v
                                .as_str()
                                .ok_or_else(|| anyhow!("{path}: `x-order` lists names"))?;
                            ensure!(
                                p.contains_key(n),
                                "{path}: `x-order` names `{n}`, not a property"
                            );
                            Ok(n)
                        })
                        .collect::<Result<_>>()?,
                    Some(_) => bail!("{path}: `x-order` is a list of property names"),
                };
                let ordered = !order.is_empty();
                let names: Vec<&str> = order
                    .iter()
                    .copied()
                    .chain(p.keys().map(String::as_str).filter(|k| !order.contains(k)))
                    .collect();
                let mut props = Vec::new();
                for name in names {
                    let child = compile_node(nodes, &p[name], &format!("{path}.{name}"))?;
                    props.push((name.to_string(), child));
                }
                let mut required = vec![false; props.len()];
                for r in o
                    .get("required")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let r = r
                        .as_str()
                        .ok_or_else(|| anyhow!("{path}: `required` lists names"))?;
                    let i = props
                        .iter()
                        .position(|(name, _)| name == r)
                        .ok_or_else(|| anyhow!("{path}: required `{r}` is not in `properties`"))?;
                    required[i] = true;
                }
                Node::Object {
                    props,
                    required,
                    ordered,
                }
            }
        },
        "array" => {
            let items = match o.get("items") {
                Some(s) => compile_node(nodes, s, &format!("{path}[]"))?,
                None => push(nodes, Node::Any),
            };
            let min = count("minItems")?.unwrap_or(0);
            let max = count("maxItems")?;
            if max.is_some_and(|m| m < min) {
                bail!("{path}: `minItems` is above `maxItems`");
            }
            Node::Array { items, min, max }
        }
        "string" => {
            let min = count("minLength")?.unwrap_or(0);
            let max = count("maxLength")?;
            if max.is_some_and(|m| m < min) {
                bail!("{path}: `minLength` is above `maxLength`");
            }
            Node::Str {
                values: None,
                min,
                max,
            }
        }
        "integer" | "number" => {
            let min = bound("minimum")?.unwrap_or(f64::NEG_INFINITY);
            let max = bound("maximum")?.unwrap_or(f64::INFINITY);
            let integer = t == "integer";
            if min > max || (integer && min.ceil() > max.floor()) {
                bail!("{path}: no {t} lies in [{min}, {max}]");
            }
            Node::Num {
                integer,
                min,
                max,
                values: None,
            }
        }
        "boolean" => Node::Bool { t: true, f: true },
        "null" => Node::Null,
        other => bail!("{path}: unknown type `{other}`"),
    };
    Ok(push(nodes, node))
}

/// `enum` / `const`: the values, grouped by JSON type.
fn compile_values(nodes: &mut Vec<Node>, values: &[Value], path: &str) -> Result<NodeId> {
    let (mut strs, mut nums) = (Vec::new(), Vec::new());
    let (mut t, mut f, mut null) = (false, false, false);
    for v in values {
        match v {
            Value::String(s) => strs.push(s.clone()),
            Value::Number(n) => nums.push(n.to_string()),
            Value::Bool(true) => t = true,
            Value::Bool(false) => f = true,
            Value::Null => null = true,
            _ => bail!("{path}: `enum` / `const` of objects or arrays is not supported"),
        }
    }
    let mut ids = Vec::new();
    if !strs.is_empty() {
        ids.push(push(
            nodes,
            Node::Str {
                values: Some(strs),
                min: 0,
                max: None,
            },
        ));
    }
    if !nums.is_empty() {
        ids.push(push(
            nodes,
            Node::Num {
                integer: false,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                values: Some(nums),
            },
        ));
    }
    if t || f {
        ids.push(push(nodes, Node::Bool { t, f }));
    }
    if null {
        ids.push(push(nodes, Node::Null));
    }
    union(nodes, ids, path)
}

/// One node from alternatives: itself when one, [`Node::Any`] when any is,
/// else a [`Node::Union`] of different JSON types (flattened).
fn union(nodes: &mut Vec<Node>, ids: Vec<NodeId>, path: &str) -> Result<NodeId> {
    let mut flat = Vec::new();
    for id in ids {
        match &nodes[id] {
            Node::Any => return Ok(id),
            Node::Union(inner) => flat.extend(inner.iter().copied()),
            _ => flat.push(id),
        }
    }
    match flat.len() {
        0 => bail!("{path}: no value is admitted"),
        1 => Ok(flat[0]),
        _ => {
            let kind = |id: NodeId| match &nodes[id] {
                Node::AnyObject | Node::Object { .. } => Kind::Object,
                Node::Array { .. } => Kind::Array,
                Node::Str { .. } => Kind::Str,
                Node::Num { .. } => Kind::Num,
                Node::Bool { .. } => Kind::Bool,
                Node::Null => Kind::Null,
                Node::Any | Node::Union(_) => unreachable!("flattened"),
            };
            for (i, &a) in flat.iter().enumerate() {
                if flat[..i].iter().any(|&b| kind(b) == kind(a)) {
                    bail!("{path}: alternatives must be of different JSON types");
                }
            }
            Ok(push(nodes, Node::Union(flat)))
        }
    }
}

/// What a number may go on with, as in JSON's grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

impl NumState {
    fn complete(self) -> bool {
        matches!(self, Self::Zero | Self::Int | Self::Frac | Self::ExpDigits)
    }

    fn next(self, c: char) -> Option<Self> {
        use NumState::*;
        Some(match (self, c) {
            (Sign, '0') => Zero,
            (Sign, '1'..='9') => Int,
            (Int, '0'..='9') => Int,
            (Zero | Int, '.') => Dot,
            (Dot | Frac, '0'..='9') => Frac,
            (Zero | Int | Frac, 'e' | 'E') => Exp,
            (Exp, '+' | '-') => ExpSign,
            (Exp | ExpSign | ExpDigits, '0'..='9') => ExpDigits,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
struct StrAt {
    node: NodeId,
    /// The string so far, escapes decoded.
    text: String,
    len: usize,
    escape: bool,
    /// `\u` hex digits still to come, and those read so far.
    hex: u8,
    code: u32,
}

#[derive(Debug, Clone)]
struct NumAt {
    node: NodeId,
    text: String,
    state: NumState,
}

#[derive(Debug, Clone)]
enum At {
    /// Before a value of this node.
    Value(NodeId),
    Str(StrAt),
    Num(NumAt),
    /// In `true` / `false` / `null`: the rest of the word.
    Word {
        word: &'static str,
        at: u8,
    },
    /// In a value of [`Node::Any`] / [`Node::AnyObject`].
    Any(JsonPrefix),
    /// Between the parts of the innermost container.
    Frame,
    /// The value is over.
    Done,
}

#[derive(Debug, Clone)]
enum ObjAt {
    Key { first: bool },
    InKey(String),
    Colon(usize),
    Value(usize),
    After,
}

#[derive(Debug, Clone)]
enum ArrAt {
    Start,
    Value,
    After,
}

#[derive(Debug, Clone)]
enum Frame {
    Obj {
        node: NodeId,
        seen: Vec<bool>,
        at: ObjAt,
    },
    Arr {
        node: NodeId,
        count: usize,
        at: ArrAt,
    },
}

/// A prefix of a value a [`JsonSchema`] admits, fed a character at a time.
/// Clone it to try a candidate: a refused character leaves it spent.
#[derive(Debug, Clone)]
pub struct SchemaPrefix {
    schema: JsonSchema,
    stack: Vec<Frame>,
    at: At,
    whitespace: u8,
}

impl SchemaPrefix {
    /// Whether the value is over: nothing but whitespace may follow.
    pub fn done(&self) -> bool {
        matches!(self.at, At::Done)
    }

    /// Whether one whole admitted value has been read (a top-level number
    /// is whole but may yet go on).
    pub fn complete(&self) -> bool {
        match &self.at {
            At::Done => true,
            At::Num(n) => self.stack.is_empty() && self.number_ends(n),
            At::Any(p) => self.stack.is_empty() && p.complete(),
            _ => false,
        }
    }

    /// Feed all of `s`; false at the first character that does not fit.
    pub fn feed_str(&mut self, s: &str) -> bool {
        s.chars().all(|c| self.feed(c))
    }

    /// How many characters of the scalar or key in progress are written
    /// (0 between values).
    pub fn value_chars(&self) -> usize {
        match &self.at {
            At::Str(s) => s.len,
            At::Num(n) => n.text.chars().count(),
            At::Frame => match self.stack.last() {
                Some(Frame::Obj {
                    at: ObjAt::InKey(k),
                    ..
                }) => k.chars().count(),
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Read `c`; false when no admitted value continues this way.
    pub fn feed(&mut self, c: char) -> bool {
        // Between tokens; not inside a key, which is a string too.
        let in_key = matches!(
            self.stack.last(),
            Some(Frame::Obj {
                at: ObjAt::InKey(_),
                ..
            })
        );
        let outside = match self.at {
            At::Value(_) | At::Done => true,
            At::Frame => !in_key,
            _ => false,
        };
        if outside && is_space(c) {
            self.whitespace += 1;
            return self.whitespace <= MAX_WHITESPACE;
        }
        if !(outside && matches!(c, ',' | ':')) {
            self.whitespace = 0;
        }
        match std::mem::replace(&mut self.at, At::Done) {
            At::Value(node) => self.start(node, c),
            At::Frame => self.frame(c),
            At::Done => false,
            At::Str(s) => self.string(s, c),
            At::Num(n) => self.number(n, c),
            At::Word { word, at } => {
                if word.as_bytes().get(at as usize) != Some(&(c as u8)) || !c.is_ascii() {
                    return false;
                }
                if at as usize + 1 == word.len() {
                    self.value_done();
                } else {
                    self.at = At::Word { word, at: at + 1 };
                }
                true
            }
            At::Any(p) => {
                let mut next = p.clone();
                if next.feed(c) {
                    if next.done() {
                        self.value_done();
                    } else {
                        self.at = At::Any(next);
                    }
                    true
                } else if p.complete() {
                    // A number ends at the first character not its own.
                    self.value_done();
                    self.feed(c)
                } else {
                    false
                }
            }
        }
    }

    fn node(&self, id: NodeId) -> &Node {
        self.schema.node(id)
    }

    /// The first character of a value of `node`.
    fn start(&mut self, node: NodeId, c: char) -> bool {
        let schema = self.schema.clone();
        match schema.node(node) {
            Node::Any => self.start_any(c),
            Node::AnyObject => c == '{' && self.start_any(c),
            Node::Object { props, .. } if c == '{' => {
                self.stack.push(Frame::Obj {
                    node,
                    seen: vec![false; props.len()],
                    at: ObjAt::Key { first: true },
                });
                self.at = At::Frame;
                true
            }
            Node::Array { .. } if c == '[' => {
                self.stack.push(Frame::Arr {
                    node,
                    count: 0,
                    at: ArrAt::Start,
                });
                self.at = At::Frame;
                true
            }
            Node::Str { .. } if c == '"' => {
                self.at = At::Str(StrAt {
                    node,
                    text: String::new(),
                    len: 0,
                    escape: false,
                    hex: 0,
                    code: 0,
                });
                true
            }
            Node::Num { .. } => {
                let state = match c {
                    '-' => NumState::Sign,
                    '0' => NumState::Zero,
                    '1'..='9' => NumState::Int,
                    _ => return false,
                };
                let n = NumAt {
                    node,
                    text: c.to_string(),
                    state,
                };
                if !self.number_viable(&n) {
                    return false;
                }
                self.at = At::Num(n);
                true
            }
            Node::Bool { t, f } => {
                let word = match c {
                    't' if *t => "true",
                    'f' if *f => "false",
                    _ => return false,
                };
                self.at = At::Word { word, at: 1 };
                true
            }
            Node::Null if c == 'n' => {
                self.at = At::Word {
                    word: "null",
                    at: 1,
                };
                true
            }
            Node::Union(alts) => {
                let kind = match c {
                    '{' => Kind::Object,
                    '[' => Kind::Array,
                    '"' => Kind::Str,
                    '-' | '0'..='9' => Kind::Num,
                    't' | 'f' => Kind::Bool,
                    'n' => Kind::Null,
                    _ => return false,
                };
                match alts.iter().find(|&&a| self.schema.kind(a) == Some(kind)) {
                    Some(&a) => self.start(a, c),
                    None => false,
                }
            }
            _ => false,
        }
    }

    fn start_any(&mut self, c: char) -> bool {
        let mut p = JsonPrefix::new();
        if !p.feed(c) {
            return false;
        }
        self.at = At::Any(p);
        true
    }

    /// A character between the parts of the innermost container.
    fn frame(&mut self, c: char) -> bool {
        let Some(frame) = self.stack.last() else {
            return false;
        };
        match frame.clone() {
            Frame::Obj { node, seen, at } => {
                let schema = self.schema.clone();
                let Node::Object {
                    props,
                    required,
                    ordered,
                } = schema.node(node)
                else {
                    unreachable!("an object frame is of an object node");
                };
                // A property that may come next: not written yet and, in an
                // ordered object, past the last written with no required one
                // skipped (it could not be written after).
                let last = (0..props.len()).rev().find(|&i| seen[i]);
                let unseen = |i: usize| {
                    !seen[i]
                        && (!*ordered
                            || last.is_none_or(|l| i > l)
                                && (last.map_or(0, |l| l + 1)..i).all(|j| !required[j]))
                };
                let all_required = (0..props.len()).all(|i| !required[i] || seen[i]);
                let next = match (at, c) {
                    (ObjAt::Key { .. }, '"') if (0..props.len()).any(unseen) => {
                        ObjAt::InKey(String::new())
                    }
                    (ObjAt::Key { first: true }, '}') | (ObjAt::After, '}') if all_required => {
                        return self.close();
                    }
                    (ObjAt::InKey(key), '"') => {
                        match (0..props.len()).find(|&i| unseen(i) && props[i].0 == key) {
                            Some(i) => ObjAt::Colon(i),
                            None => return false,
                        }
                    }
                    (ObjAt::InKey(_), '\\') => return false,
                    (ObjAt::InKey(_), c) if (c as u32) < 0x20 => return false,
                    (ObjAt::InKey(mut key), c) => {
                        key.push(c);
                        if !(0..props.len()).any(|i| unseen(i) && props[i].0.starts_with(&key)) {
                            return false;
                        }
                        ObjAt::InKey(key)
                    }
                    (ObjAt::Colon(i), ':') => {
                        self.at = At::Value(props[i].1);
                        ObjAt::Value(i)
                    }
                    (ObjAt::After, ',') if (0..props.len()).any(unseen) => {
                        ObjAt::Key { first: false }
                    }
                    _ => return false,
                };
                if let Some(Frame::Obj { at, .. }) = self.stack.last_mut() {
                    *at = next;
                }
                if !matches!(self.at, At::Value(_)) {
                    self.at = At::Frame;
                }
                true
            }
            Frame::Arr { node, count, at } => {
                let Node::Array { items, min, max } = *self.node(node) else {
                    unreachable!("an array frame is of an array node");
                };
                let room = max.is_none_or(|m| count < m);
                match (at, c) {
                    (ArrAt::Start, ']') if min == 0 => self.close(),
                    (ArrAt::After, ']') if count >= min => self.close(),
                    (ArrAt::After, ',') if room => {
                        self.set_arr(ArrAt::Value);
                        self.at = At::Value(items);
                        true
                    }
                    (ArrAt::Start, c) if room => {
                        self.set_arr(ArrAt::Value);
                        self.start(items, c)
                    }
                    _ => false,
                }
            }
        }
    }

    fn set_arr(&mut self, next: ArrAt) {
        if let Some(Frame::Arr { at, .. }) = self.stack.last_mut() {
            *at = next;
        }
    }

    fn close(&mut self) -> bool {
        self.stack.pop();
        self.value_done();
        true
    }

    /// A value ended: its container's next part, or done.
    fn value_done(&mut self) {
        match self.stack.last_mut() {
            None => self.at = At::Done,
            Some(Frame::Obj { seen, at, .. }) => {
                if let ObjAt::Value(i) = *at {
                    seen[i] = true;
                }
                *at = ObjAt::After;
                self.at = At::Frame;
            }
            Some(Frame::Arr { count, at, .. }) => {
                *count += 1;
                *at = ArrAt::After;
                self.at = At::Frame;
            }
        }
    }

    fn string(&mut self, mut s: StrAt, c: char) -> bool {
        let schema = self.schema.clone();
        let Node::Str { values, min, max } = schema.node(s.node) else {
            unreachable!("a string is of a string node");
        };
        // Whether `ch` may come next.
        let fits = |s: &StrAt, ch: char| {
            if max.is_some_and(|m| s.len >= m) {
                return false;
            }
            match &values {
                Some(vs) => {
                    let mut t = s.text.clone();
                    t.push(ch);
                    vs.iter().any(|v| v.starts_with(&t))
                }
                None => true,
            }
        };
        // Whether an escape decoding to a code in `lo..=hi` can come next:
        // room for a character, and (with an enum) a value going on with
        // one there that JSON cannot write plainly (spelling `sub` as
        // `s\u0075b` is the same string in many more tokens). An escape is read whole before it is matched, so every
        // digit must keep some match open, or decoding strands mid-escape.
        let decodable = |s: &StrAt, lo: u32, hi: u32| {
            if max.is_some_and(|m| s.len >= m) {
                return false;
            }
            values.as_ref().is_none_or(|vs| {
                vs.iter().any(|v| {
                    v.strip_prefix(s.text.as_str())
                        .and_then(|rest| rest.chars().next())
                        .is_some_and(|ch| {
                            let needs = matches!(ch, '"' | '\\') || (ch as u32) < 0x20;
                            needs && (lo..=hi).contains(&(ch as u32))
                        })
                })
            })
        };
        let decoded = if s.hex > 0 {
            let Some(d) = c.to_digit(16) else {
                return false;
            };
            s.code = s.code * 16 + d;
            s.hex -= 1;
            if s.hex > 0 {
                let span = 1u32 << (4 * s.hex);
                if !decodable(&s, s.code * span, s.code * span + span - 1) {
                    return false;
                }
                self.at = At::Str(s);
                return true;
            }
            char::from_u32(s.code).unwrap_or('\u{FFFD}')
        } else if s.escape {
            s.escape = false;
            match c {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => '\u{8}',
                'f' => '\u{c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' if decodable(&s, 0, 0xFFFF) => {
                    s.hex = 4;
                    s.code = 0;
                    self.at = At::Str(s);
                    return true;
                }
                _ => return false,
            }
        } else {
            match c {
                '"' => {
                    let whole = values.as_ref().is_none_or(|vs| vs.contains(&s.text));
                    if s.len < *min || !whole {
                        return false;
                    }
                    self.value_done();
                    return true;
                }
                // An escape only where some character may still come
                // (`\u` reaches every one in the BMP).
                '\\' => {
                    if !decodable(&s, 0, 0xFFFF) {
                        return false;
                    }
                    s.escape = true;
                    self.at = At::Str(s);
                    return true;
                }
                c if (c as u32) < 0x20 => return false,
                c => c,
            }
        };
        if !fits(&s, decoded) {
            return false;
        }
        s.text.push(decoded);
        s.len += 1;
        self.at = At::Str(s);
        true
    }

    fn number(&mut self, n: NumAt, c: char) -> bool {
        if let Some(state) = n.state.next(c) {
            let mut next = n.clone();
            next.text.push(c);
            next.state = state;
            if self.number_allows(&n, c) && self.number_viable(&next) {
                self.at = At::Num(next);
                return true;
            }
        }
        // A number ends at the first character not its own.
        if !self.number_ends(&n) {
            return false;
        }
        self.value_done();
        self.feed(c)
    }

    /// Whether `c` may follow `n` at all (no fraction for an integer, no
    /// exponent where a bound is checked digit by digit).
    fn number_allows(&self, n: &NumAt, c: char) -> bool {
        let Node::Num {
            integer,
            min,
            max,
            values,
        } = self.node(n.node)
        else {
            unreachable!("a number is of a number node");
        };
        let bounded = min.is_finite() || max.is_finite();
        match c {
            '.' => !integer,
            'e' | 'E' => !integer && (values.is_some() || !bounded),
            _ => true,
        }
    }

    /// Whether some admitted number begins with `n.text`.
    fn number_viable(&self, n: &NumAt) -> bool {
        let Node::Num {
            integer,
            min,
            max,
            values,
        } = self.node(n.node)
        else {
            unreachable!("a number is of a number node");
        };
        if let Some(vs) = values {
            return vs.iter().any(|v| v.starts_with(&n.text));
        }
        reachable(&n.text, n.state, *integer, *min, *max)
    }

    /// Whether the number may end here, whole and admitted.
    fn number_ends(&self, n: &NumAt) -> bool {
        if !n.state.complete() {
            return false;
        }
        let Node::Num {
            min, max, values, ..
        } = self.node(n.node)
        else {
            unreachable!("a number is of a number node");
        };
        if let Some(vs) = values {
            return vs.contains(&n.text);
        }
        n.text.parse::<f64>().is_ok_and(|x| x >= *min && x <= *max)
    }
}

/// Whether a number starting with `text` (no exponent) can still land in
/// `[min, max]`. A negative one is mirrored onto the positives; then each
/// state's completions are intervals of magnitudes.
fn reachable(text: &str, state: NumState, integer: bool, min: f64, max: f64) -> bool {
    if min == f64::NEG_INFINITY && max == f64::INFINITY {
        return true;
    }
    let (neg, body) = match text.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, text),
    };
    let (lo, hi) = if neg { (-max, -min) } else { (min, max) };
    // `[a, b)` (or `[a, b]` when `closed`) meets `[lo, hi]`.
    let meets = |a: f64, b: f64, closed: bool| a <= hi && if closed { lo <= b } else { lo < b };
    match state {
        NumState::Sign => meets(0.0, f64::INFINITY, true),
        NumState::Zero if integer => meets(0.0, 0.0, true),
        NumState::Zero => meets(0.0, 1.0, false),
        NumState::Int => {
            // `v` then n more digits: `[v·10ⁿ, (v+1)·10ⁿ)`, fractions filling
            // the gaps (an integer's top is `v·10ⁿ + 10ⁿ − 1`).
            let Ok(v) = body.parse::<f64>() else {
                return false;
            };
            let mut scale = 1.0f64;
            loop {
                let a = v * scale;
                if a > hi || !a.is_finite() {
                    return false;
                }
                let hit = if integer {
                    meets(a, a + scale - 1.0, true)
                } else {
                    meets(a, (v + 1.0) * scale, false)
                };
                if hit {
                    return true;
                }
                scale *= 10.0;
            }
        }
        NumState::Dot | NumState::Frac => {
            let digits = body.split_once('.').map_or(0, |(_, f)| f.len());
            let Ok(x) = body.trim_end_matches('.').parse::<f64>() else {
                return false;
            };
            meets(x, x + 10f64.powi(-(digits as i32)), false)
        }
        // Exponents are only written where nothing is bounded.
        NumState::Exp | NumState::ExpSign | NumState::ExpDigits => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema(s: Value) -> JsonSchema {
        JsonSchema::compile(&s).unwrap()
    }

    fn accepts(s: &JsonSchema, text: &str) -> bool {
        s.prefix().feed_str(text)
    }

    fn whole(s: &JsonSchema, text: &str) -> bool {
        let mut p = s.prefix();
        p.feed_str(text) && p.complete()
    }

    /// Every text a prefix calls whole parses, and the schema's own
    /// check agrees with it.
    fn admitted(s: &JsonSchema, text: &str) -> bool {
        let ok = whole(s, text);
        if ok {
            let v: Value = serde_json::from_str(text).unwrap();
            assert_eq!(s.check(&v), Ok(()), "{text}");
        }
        ok
    }

    fn params() -> JsonSchema {
        schema(json!({
            "type": "object",
            "properties": {
                "unit": {"type": "string", "enum": ["km", "mi", "m"]},
                "range": {"type": "array", "items": {"type": "number", "minimum": 0.5, "maximum": 100},
                         "minItems": 2, "maxItems": 2},
                "count": {"type": "integer", "minimum": 1, "maximum": 64},
                "exact": {"type": ["boolean", "null"]},
                "note": {"type": "string", "maxLength": 4}
            },
            "required": ["unit", "range", "count"]
        }))
    }

    #[test]
    fn admitted_values_are_whole_and_check() {
        let s = params();
        for text in [
            r#"{"unit": "km", "range": [8, 12.5], "count": 20}"#,
            r#"{"count":64,"range":[0.5,100],"unit":"m","exact":null}"#,
            r#"{ "unit" : "mi" , "range" : [ 1 , 2 ] , "count" : 1 , "exact" : true, "note": "abc" }"#,
        ] {
            assert!(admitted(&s, text), "{text}");
        }
    }

    #[test]
    fn what_the_schema_rules_out_is_refused() {
        let s = params();
        for text in [
            r#"{"un"#.to_owned() + "x",        // no such key
            r#"{"unit": "ft"#.into(),          // not in the enum
            r#"{"unit": "km", "unit""#.into(), // a key twice
            r#"{"unit": "km"}"#.into(),        // required missing
            r#"{"count": 0"#.into(),           // below the minimum (0 ends there)
            r#"{"count": 65,"#.into(),         // above the maximum
            r#"{"count": 7"#.to_owned() + "0", // 70 > 64
            r#"{"count": 1."#.into(),          // an integer has no fraction
            r#"{"range": [8]"#.into(),         // too few items
            r#"{"range": [8, 9, "#.into(),     // too many
            r#"{"range": [200"#.into(),        // 200 > 100
            r#"{"range": [0.1"#.into(),        // 0.1 < 0.5
            r#"{"range": [1e"#.into(),         // no exponent where bounded
            r#"{"exact": 1"#.into(),           // neither boolean nor null
            r#"{"note": "abcde"#.into(),       // longer than 4
            r#"{"un\"#.into(),                 // no escapes in keys
            "{\"un\tit".into(),                // a raw tab inside a key
        ] {
            assert!(!accepts(&s, &text), "{text}");
        }
    }

    #[test]
    fn prefixes_are_accepted_but_not_whole() {
        let s = params();
        for text in [
            r#"{"#,
            r#"{"un"#,
            r#"{"unit": "k"#,
            r#"{"range": [8, 1"#,
            r#"{"count": 6"#,
        ] {
            assert!(accepts(&s, text), "{text}");
            assert!(!whole(&s, text), "{text}");
        }
    }

    /// Bounds are tracked digit by digit: a prefix is refused exactly when
    /// no number it starts lies in range, so decoding never strands.
    #[test]
    fn number_bounds_prune_exactly() {
        let int = schema(json!({"type": "integer", "minimum": 5, "maximum": 7}));
        assert!(!accepts(&int, "1")); // 1, 10–19, 100–199, … miss [5, 7]
        assert!(admitted(&int, "6"));
        assert!(!accepts(&int, "-"));
        let neg = schema(json!({"type": "integer", "minimum": -15, "maximum": -12}));
        assert!(accepts(&neg, "-1"));
        assert!(admitted(&neg, "-13"));
        assert!(!accepts(&neg, "-2"));
        let frac = schema(json!({"type": "number", "minimum": 0.5, "maximum": 0.7}));
        assert!(accepts(&frac, "0"));
        assert!(!whole(&frac, "0"));
        assert!(admitted(&frac, "0.65"));
        assert!(!accepts(&frac, "0.8"));
        // Unbounded numbers keep JSON's whole grammar.
        assert!(admitted(&schema(json!({"type": "number"})), "-2.5e-3"));
    }

    #[test]
    fn enums_consts_and_unions() {
        let s = schema(json!({"enum": ["low", "high", 3, 2.5, false, null]}));
        for text in [r#""low""#, r#""high""#, "3", "2.5", "false", "null"] {
            assert!(admitted(&s, text), "{text}");
        }
        for text in [r#""lo""#, "4", "2.", "true", "["] {
            assert!(!admitted(&s, text), "{text}");
        }
        // A letter is written as itself; what needs an escape has one.
        let escaped = format!("\"l{}u006fw\"", '\\');
        assert!(!accepts(&s, &escaped));
        let needs = schema(json!({"enum": ["a\"b", "a\nb", "a\\b", "ab"]}));
        for v in ["a\"b", "a\nb", "a\\b", "ab"] {
            assert!(admitted(&needs, &json!(v).to_string()), "{v:?}");
        }
        assert!(admitted(&needs, &format!("\"a{}u000ab\"", '\\')));
        let c = schema(json!({"const": "x"}));
        assert!(admitted(&c, r#""x""#));
        assert!(!accepts(&c, r#""y"#));
        let u = schema(
            json!({"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "integer"}}]}),
        );
        assert!(admitted(&u, r#"[1, 2]"#));
        assert!(admitted(&u, r#""s""#));
        assert!(!accepts(&u, "1"));
    }

    #[test]
    fn unconstrained_parts_take_any_json() {
        let s =
            schema(json!({"type": "object", "properties": {"meta": {}, "o": {"type": "object"}}}));
        assert!(admitted(
            &s,
            r#"{"meta": [1, {"x": null}], "o": {"k": "v"}}"#
        ));
        assert!(!accepts(&s, r#"{"o": ["#));
        assert!(admitted(&JsonSchema::any(), r#"[1, "a", {}]"#));
        assert!(whole(&JsonSchema::any(), "12"));
    }

    /// A decoder taking the lowest admitted character every step (what a
    /// model fixed on refused text falls back to) always finishes: no
    /// prefix strands it, escapes included (`"\u000` could have, before
    /// every hex digit had to keep a match open).
    #[test]
    fn a_lowest_first_walk_always_finishes() {
        for s in [
            json!({"enum": ["km", "mi", "m"]}),
            json!({"type": "integer", "minimum": 5, "maximum": 7}),
            json!({"type": "number", "minimum": 0.5, "maximum": 0.7}),
            json!({"type": "string", "minLength": 2, "maxLength": 3}),
            json!({"type": "array", "items": {"enum": [true]}, "minItems": 2, "maxItems": 3}),
            json!({"type": "object", "properties": {"k": {"const": "z"}}, "required": ["k"]}),
        ] {
            let schema = JsonSchema::compile(&s).unwrap();
            let mut p = schema.prefix();
            let mut text = String::new();
            for _ in 0..400 {
                if p.complete() {
                    break;
                }
                let c = (0u8..128)
                    .map(char::from)
                    .find(|&c| p.clone().feed(c))
                    .unwrap_or_else(|| panic!("{s}: stranded after {text:?}"));
                assert!(p.feed(c));
                text.push(c);
            }
            assert!(p.complete(), "{s}: unfinished {text:?}");
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(schema.check(&v), Ok(()), "{s}: {text:?}");
        }
        let km = JsonSchema::compile(&json!({"enum": ["km"]})).unwrap();
        let esc = |t: &str| t.replace('|', "\\");
        assert!(!accepts(&km, &esc(r#""|u000"#)));
        assert!(!accepts(&km, &esc(r#""|u006"#)));
        let quoted = JsonSchema::compile(&json!({"enum": ["\"k"]})).unwrap();
        assert!(accepts(&quoted, &esc(r#""|u002"#)));
        assert!(!accepts(&quoted, &esc(r#""|u003"#)));
        assert!(admitted(&quoted, &esc(r#""|u0022k""#)));
    }

    /// `x-order`: keys only in the listed order, optional ones skippable,
    /// required ones not (they could never be written after).
    #[test]
    fn x_order_fixes_the_key_order() {
        let s = schema(json!({
            "type": "object",
            "properties": {"k": {"type": "integer"}, "n": {"type": "integer"},
                           "op": {"enum": ["choose"]}},
            "required": ["op", "n"],
            "x-order": ["op", "n", "k"],
        }));
        assert!(admitted(&s, r#"{"op":"choose","n":5,"k":2}"#));
        assert!(admitted(&s, r#"{"op":"choose","n":5}"#));
        assert!(!accepts(&s, r#"{"k"#), "k before op");
        assert!(
            !accepts(&s, r#"{"op":"choose","k"#),
            "k before the required n"
        );
        assert!(!accepts(&s, r#"{"n"#), "n before the required op");
        // Unordered, any order goes.
        let free = schema(json!({"type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}));
        assert!(admitted(&free, r#"{"b":1,"a":2}"#));
        assert!(
            JsonSchema::compile(&json!({"type": "object", "properties": {"a": {}},
            "x-order": ["z"]}))
            .is_err()
        );
    }

    #[test]
    fn whitespace_runs_are_capped() {
        let s = JsonSchema::any();
        assert!(accepts(&s, &" ".repeat(32)));
        assert!(!accepts(&s, &" ".repeat(33)));
        // Around a comma or colon is one run; after one, a new run.
        let s = schema(json!({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "array", "items": {"type": "integer"}}},
            "required": ["a", "b"]
        }));
        let pad = " ".repeat(20);
        assert!(!accepts(&s, &format!("{{\"a\":\"x\"{pad},{pad}")));
        assert!(!accepts(&s, &format!("{{\"a\"{pad}:{pad}")));
        assert!(accepts(
            &s,
            &format!("{{\"a\": \"x\",\n{pad}\"b\":{pad}[1,\n{pad}2]}}")
        ));
    }

    #[test]
    fn unsupported_or_empty_schemas_are_errors() {
        for bad in [
            json!({"type": "string", "pattern": "^a"}),
            json!({"$ref": "#/defs/x"}),
            json!(false),
            json!({"type": "integer", "minimum": 1.5, "maximum": 1.7}),
            json!({"anyOf": [{"type": "string"}, {"type": "string", "maxLength": 2}]}),
            json!({"type": "object", "properties": {}, "required": ["x"]}),
            json!({"enum": [[1]]}),
        ] {
            assert!(JsonSchema::compile(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn check_reports_the_path() {
        let s = params();
        let e = s
            .check(&json!({"unit": "km", "range": [8, 300], "count": 3}))
            .unwrap_err();
        assert!(e.starts_with("$.range[1]"), "{e}");
        let e = s
            .check(&json!({"unit": "km", "range": [8, 9]}))
            .unwrap_err();
        assert!(e.contains("count"), "{e}");
    }
}
