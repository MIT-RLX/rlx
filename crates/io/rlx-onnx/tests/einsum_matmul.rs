// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two-operand `Einsum`s lowered to (batched) matmuls agree with a naive
//! einsum: batch, free and contracted labels in arbitrary operand/output
//! orders, multi-label contractions, and the generic fallback.

use std::collections::HashMap;

use protobuf::Message;
use rlx_onnx::{OnnxCompileLevel, OnnxModel, OnnxTensor};
use rlx_onnx_proto::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto,
    TypeProto, ValueInfoProto, attribute_proto, tensor_proto, tensor_shape_proto, type_proto,
};
use rlx_runtime::Device;

fn value_info(name: &str, dims: &[usize]) -> ValueInfoProto {
    let mut shape = TensorShapeProto::new();
    shape.dim = dims
        .iter()
        .map(|&d| {
            let mut dim = tensor_shape_proto::Dimension::new();
            dim.value = Some(tensor_shape_proto::dimension::Value::DimValue(d as i64));
            dim
        })
        .collect();
    let mut tensor = type_proto::Tensor::new();
    tensor.elem_type = Some(protobuf::EnumOrUnknown::new(tensor_proto::DataType::FLOAT));
    tensor.shape = protobuf::MessageField::some(shape);
    let mut ty = TypeProto::new();
    ty.value = Some(type_proto::Value::TensorType(tensor));
    let mut vi = ValueInfoProto::new();
    vi.name = Some(name.to_string());
    vi.type_ = protobuf::MessageField::some(ty);
    vi
}

/// Naive einsum over the full label space.
fn reference(eq: &str, a: &[f32], da: &[usize], b: &[f32], db: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let (lhs, out) = eq.split_once("->").unwrap();
    let (ta, tb) = lhs.split_once(',').unwrap();
    let (ta, tb, to): (Vec<char>, Vec<char>, Vec<char>) = (
        ta.chars().collect(),
        tb.chars().collect(),
        out.chars().collect(),
    );
    let mut size = HashMap::new();
    for (t, d) in [(&ta, da), (&tb, db)] {
        for (c, &n) in t.iter().zip(d) {
            size.insert(*c, n);
        }
    }
    let mut labels: Vec<char> = size.keys().copied().collect();
    labels.sort();
    let od: Vec<usize> = to.iter().map(|c| size[c]).collect();
    let mut outv = vec![0f32; od.iter().product::<usize>().max(1)];
    let flat = |t: &[char], d: &[usize], at: &HashMap<char, usize>| {
        t.iter().zip(d).fold(0usize, |acc, (c, &n)| acc * n + at[c])
    };
    let total: usize = labels.iter().map(|c| size[c]).product();
    let mut at: HashMap<char, usize> = labels.iter().map(|&c| (c, 0)).collect();
    for mut lin in 0..total {
        for &c in labels.iter().rev() {
            at.insert(c, lin % size[&c]);
            lin /= size[&c];
        }
        outv[flat(&to, &od, &at)] += a[flat(&ta, da, &at)] * b[flat(&tb, db, &at)];
    }
    (outv, od)
}

fn run(eq: &str, da: &[usize], db: &[usize]) {
    let (lhs, out) = eq.split_once("->").unwrap();
    let (ta, tb) = lhs.split_once(',').unwrap();
    let mut size = HashMap::new();
    for (t, d) in [(ta, da), (tb, db)] {
        for (c, &n) in t.chars().zip(d) {
            size.insert(c, n);
        }
    }
    let od: Vec<usize> = out.chars().map(|c| size[&c]).collect();
    let mut s = 7u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    };
    let a = rnd(da.iter().product());
    let b = rnd(db.iter().product());

    let mut node = NodeProto::new();
    node.op_type = Some("Einsum".into());
    node.input = vec!["a".into(), "b".into()];
    node.output = vec!["y".into()];
    let mut attr = AttributeProto::new();
    attr.name = Some("equation".into());
    attr.type_ = Some(protobuf::EnumOrUnknown::new(
        attribute_proto::AttributeType::STRING,
    ));
    attr.s = Some(eq.as_bytes().to_vec());
    node.attribute.push(attr);
    let mut graph = GraphProto::new();
    graph.name = Some("einsum".into());
    graph.node.push(node);
    graph.input = vec![value_info("a", da), value_info("b", db)];
    graph.output = vec![value_info("y", &od)];
    let mut model = ModelProto::new();
    model.ir_version = Some(8);
    let mut opset = OperatorSetIdProto::new();
    opset.version = Some(17);
    model.opset_import.push(opset);
    model.graph = protobuf::MessageField::some(graph);
    let path = std::env::temp_dir().join(format!(
        "rlx-einsum-{}-{}.onnx",
        std::process::id(),
        eq.replace([',', '>', '-'], "_")
    ));
    std::fs::write(&path, model.write_to_bytes().unwrap()).unwrap();

    let mut m = OnnxModel::load_native(&path, Device::Cpu, OnnxCompileLevel::Level3, 1).unwrap();
    let _ = std::fs::remove_file(&path);
    let feed = HashMap::from([
        ("a".to_string(), OnnxTensor::F32(a.clone())),
        ("b".to_string(), OnnxTensor::F32(b.clone())),
    ]);
    let out = m.run(&feed).unwrap();
    let OnnxTensor::F32(got) = &out[0] else {
        panic!("expected f32")
    };
    let (want, _) = reference(eq, &a, da, &b, db);
    assert_eq!(got.len(), want.len(), "{eq}: size");
    let err = got
        .iter()
        .zip(&want)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-4, "{eq}: max |diff| {err}");
}

#[test]
fn two_operand_einsums_match_reference() {
    run("kcp,pcd->kd", &[13, 6, 9], &[9, 6, 5]); // ALIKED descriptor aggregation
    run("ij,jk->ik", &[7, 11], &[11, 3]);
    run("ij,kj->ik", &[7, 11], &[4, 11]);
    run("bij,bjk->bik", &[2, 5, 6], &[2, 6, 4]);
    run("bhqd,bhkd->bhqk", &[1, 3, 5, 8], &[1, 3, 7, 8]);
    run("abc,cd->dba", &[2, 3, 4], &[4, 5]); // permuted output
    run("bn,bnd->bd", &[3, 6], &[3, 6, 4]); // batch + contraction, no M
    run("i,i->", &[9], &[9]); // full contraction to a scalar
    run("ij,jk->ki", &[4, 6], &[6, 5]);
}
