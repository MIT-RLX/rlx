// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Harvest a flat `name -> TensorMeta` table from an unpickled torch
//! state dict. State dicts are normally a flat `OrderedDict` of dotted
//! keys; we still recurse into nested mappings (joining with `.`) and
//! reach through a top-level tuple/list wrapper, so both `torch.save(
//! model.state_dict())` and the occasional `{"state_dict": …}` layout
//! resolve correctly.

use std::collections::BTreeMap;

use anyhow::{Result, bail};

use crate::pickle::{TensorMeta, Value};

/// Walk a decoded pickle root and collect every tensor leaf, keyed by its
/// dotted path.
pub fn collect_state_dict(root: &Value) -> Result<BTreeMap<String, TensorMeta>> {
    let mut out = BTreeMap::new();
    let dict = find_mapping(root).ok_or_else(|| anyhow_no_mapping(root))?;
    walk(&dict, "", &mut out);
    if out.is_empty() {
        bail!("no tensors found in checkpoint (is this a state dict?)");
    }
    Ok(out)
}

fn anyhow_no_mapping(root: &Value) -> anyhow::Error {
    anyhow::anyhow!(
        "checkpoint root is not a mapping (got {:?})",
        root_kind(root)
    )
}

fn root_kind(v: &Value) -> &'static str {
    match v {
        Value::Dict(_) => "dict",
        Value::Tuple(_) => "tuple",
        Value::List(_) => "list",
        Value::Tensor(_) => "tensor",
        _ => "scalar/other",
    }
}

/// Find the first dict either at the root or one level inside a wrapper.
fn find_mapping(v: &Value) -> Option<Vec<(Value, Value)>> {
    match v {
        Value::Dict(d) => Some(d.borrow().clone()),
        Value::Tuple(t) => t.iter().find_map(find_mapping),
        Value::List(l) => l.borrow().iter().find_map(find_mapping),
        _ => None,
    }
}

fn walk(entries: &[(Value, Value)], prefix: &str, out: &mut BTreeMap<String, TensorMeta>) {
    for (k, v) in entries {
        let key = match k {
            Value::Str(s) => s.to_string(),
            Value::Int(i) => i.to_string(),
            _ => continue,
        };
        let path = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        match v {
            Value::Tensor(t) => {
                out.insert(path, t.clone());
            }
            Value::Dict(d) => walk(&d.borrow(), &path, out),
            // A list or tuple of state dicts (or tensors), e.g. one per
            // module: its items are keyed by index, `name.0.weight`.
            Value::List(l) => walk(&indexed(l.borrow().iter()), &path, out),
            Value::Tuple(t) => walk(&indexed(t.iter()), &path, out),
            _ => {}
        }
    }
}

/// Sequence items as `(index, item)` entries for [`walk`].
fn indexed<'a>(items: impl Iterator<Item = &'a Value>) -> Vec<(Value, Value)> {
    items
        .enumerate()
        .map(|(i, v)| (Value::Int(i as i64), v.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn tensor() -> Value {
        Value::Tensor(TensorMeta {
            storage_key: "0".into(),
            dtype: DType::F32,
            shape: vec![2],
            stride: vec![1],
            offset: 0,
        })
    }

    fn dict(items: Vec<(&str, Value)>) -> Value {
        Value::Dict(Rc::new(RefCell::new(
            items
                .into_iter()
                .map(|(k, v)| (Value::Str(Rc::from(k)), v))
                .collect(),
        )))
    }

    /// A list of state dicts (one per module) is walked with index keys.
    #[test]
    fn lists_of_state_dicts_are_walked_by_index() {
        let list = Value::List(Rc::new(RefCell::new(vec![
            dict(vec![("w", tensor())]),
            dict(vec![("w", tensor()), ("b", tensor())]),
        ])));
        let root = dict(vec![("configs", Value::None), ("dense", list)]);
        let names: Vec<String> = collect_state_dict(&root).unwrap().into_keys().collect();
        assert_eq!(names, vec!["dense.0.w", "dense.1.b", "dense.1.w"]);
    }
}
