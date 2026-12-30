// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The exported shader computes what the CPU backend computes.
//!
//! Each graph is exported, validated as WGSL by naga (as wgpu does before it
//! compiles a module), run on the GPU through a host written only from the
//! manifest, and compared with `Session::new(Device::Cpu)` on the same
//! inputs and weights. The GPU half is skipped where there is no adapter;
//! validation always runs.

use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};
use rlx_shader::{ExportError, ExportOptions, ShaderModule, WeightStorage, export_wgsl};

fn ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 11) % 23) as f32 - 11.0) / 7.0)
        .collect()
}

fn f32s(shape: &[usize]) -> Shape {
    Shape::new(shape, DType::F32)
}

fn validate(m: &ShaderModule) {
    let module = naga::front::wgsl::parse_str(&m.wgsl)
        .unwrap_or_else(|e| panic!("{}\n{}", e.emit_to_string(&m.wgsl), m.wgsl));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}\n{}", m.wgsl));
}

/// Whether wgpu's adapter is a software one (llvmpipe, WARP).
fn software_adapter() -> bool {
    let instance = wgpu::Instance::default();
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .is_ok_and(|a| a.get_info().device_type == wgpu::DeviceType::Cpu)
}

/// Runs the module the way any host would: from the manifest's numbers only.
fn run_gpu(m: &ShaderModule, inputs: &[(&str, &[f32])]) -> Option<Vec<Vec<f32>>> {
    run_gpu_sized(m, inputs, None)
}

/// With a dynamic-size module, `size` is the `[width, height]` to run at:
/// inputs are given and outputs read at that size, contiguous.
fn run_gpu_sized(
    m: &ShaderModule,
    inputs: &[(&str, &[f32])],
    size: Option<[u32; 2]>,
) -> Option<Vec<Vec<f32>>> {
    use wgpu::util::DeviceExt;
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let features = if F16.with(|f| f.get()) {
        wgpu::Features::SHADER_F16
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        ..Default::default()
    }))
    .ok()?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rlx-shader"),
        source: wgpu::ShaderSource::Wgsl(m.wgsl.as_str().into()),
    });
    let mut arena = vec![0f32; m.arena_len];
    for slot in &m.inputs {
        let (_, v) = inputs
            .iter()
            .find(|(n, _)| *n == slot.name)
            .expect("input given");
        arena[slot.offset..slot.offset + v.len()].copy_from_slice(v);
    }
    let arena_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("arena"),
        contents: &arena
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let weights_buf = (!m.weights.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weights"),
            contents: &m.weights_le_bytes(),
            usage: wgpu::BufferUsages::STORAGE,
        })
    });
    // One explicit layout for every pass: an auto layout would list only the
    // bindings each entry point reads.
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut layout_entries = vec![storage(1, false)];
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 1,
        resource: arena_buf.as_entire_binding(),
    }];
    let size_buf = size.map(|s| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("size"),
            contents: &[s[0].to_le_bytes(), s[1].to_le_bytes()].concat(),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    });
    if let Some(b) = &size_buf {
        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: b.as_entire_binding(),
        });
    }
    if let Some(w) = &weights_buf {
        layout_entries.push(storage(0, true));
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: w.as_entire_binding(),
        });
    }
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout_entries,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for p in &m.passes {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&p.entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(&p.entry),
                compilation_options: Default::default(),
                cache: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(p.workgroups[0], p.workgroups[1], p.workgroups[2]);
        }
    }
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (m.arena_len * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&arena_buf, 0, &read, 0, (m.arena_len * 4) as u64);
    queue.submit([encoder.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    let bytes = read.slice(..).get_mapped_range().ok()?.to_vec();
    let all: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some(
        m.outputs
            .iter()
            .map(|o| {
                let len = match size {
                    Some([w, h]) if o.shape.len() == 4 => {
                        o.shape[0] * o.shape[1] * (w * h) as usize
                    }
                    _ => o.len(),
                };
                all[o.offset..o.offset + len].to_vec()
            })
            .collect(),
    )
}

fn run_cpu(g: Graph, inputs: &[(&str, &[f32])], params: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
    let mut c = Session::new(Device::Cpu).compile(g);
    for (name, v) in params {
        c.set_param(name, v);
    }
    c.run(inputs)
}

/// Export, validate, run both ways; worst absolute difference over all
/// outputs, relative to the outputs' largest magnitude.
fn check(
    name: &str,
    g: Graph,
    inputs: &[(&str, &[f32])],
    params: &[(&str, &[f32])],
    opts: &ExportOptions,
) -> Option<f32> {
    let m = export_wgsl(&g, params, opts).unwrap_or_else(|e| panic!("{name}: {e}"));
    validate(&m);
    let gpu = run_gpu(&m, inputs)?;
    let cpu = run_cpu(g, inputs, params);
    assert_eq!(gpu.len(), cpu.len(), "{name}: output count");
    let mut worst = 0f32;
    for (a, b) in gpu.iter().zip(&cpu) {
        assert_eq!(a.len(), b.len(), "{name}: output length");
        let scale = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() == y.is_finite(), "{name}: {x} against {y}");
            if y.is_finite() {
                worst = worst.max((x - y).abs() / scale);
            }
        }
    }
    eprintln!("{name}: worst relative difference {worst:.2e}");
    Some(worst)
}

fn conv_case(
    c: usize,
    o: usize,
    k: usize,
    s: usize,
    p: usize,
    d: usize,
    groups: usize,
    bias: bool,
) -> (Graph, Vec<(String, Vec<f32>)>) {
    let mut g = Graph::new("conv");
    let x = g.input("x", f32s(&[2, c, 9, 7]));
    let w = g.param("w", f32s(&[o, c / groups, k, k]));
    let mut y = g.conv2d(x, w, [k, k], [s, s], [p, p], [d, d], groups);
    let mut params = vec![("w".to_string(), ramp(o * (c / groups) * k * k, 3))];
    if bias {
        let b = g.param("b", f32s(&[1, o, 1, 1]));
        let shape = g.node(y).shape.clone();
        y = g.binary(BinaryOp::Add, y, b, shape);
        params.push(("b".to_string(), ramp(o, 5)));
    }
    g.set_outputs(vec![y]);
    (g, params)
}

fn as_refs(v: &[(String, Vec<f32>)]) -> Vec<(&str, &[f32])> {
    v.iter().map(|(n, x)| (n.as_str(), x.as_slice())).collect()
}

#[test]
fn convolutions_match_the_cpu_backend() {
    let x = ramp(2 * 4 * 9 * 7, 1);
    for (name, c, o, k, s, p, d, groups, bias) in [
        ("3x3 pad 1", 4, 6, 3, 1, 1, 1, 1, true),
        ("strided", 4, 5, 3, 2, 1, 1, 1, false),
        ("dilated", 4, 3, 3, 1, 2, 2, 1, true),
        ("grouped", 4, 6, 3, 1, 1, 1, 2, false),
        ("depthwise", 4, 4, 3, 1, 1, 1, 4, true),
        ("1x1", 4, 8, 1, 1, 0, 1, 1, false),
    ] {
        let (g, params) = conv_case(c, o, k, s, p, d, groups, bias);
        let Some(e) = check(
            name,
            g,
            &[("x", &x)],
            &as_refs(&params),
            &ExportOptions::default(),
        ) else {
            return;
        };
        assert!(e < 1e-5, "{name}: {e:e}");
    }
}

#[test]
fn transposed_convolution_matches() {
    let mut g = Graph::new("up");
    let x = g.input("x", f32s(&[1, 4, 5, 6]));
    let w = g.param("w", f32s(&[4, 3, 2, 2]));
    let y = g.conv_transpose2d(x, w, [2, 2], [2, 2], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    let (xv, wv) = (ramp(120, 2), ramp(48, 7));
    let Some(e) = check(
        "conv_transpose 2x",
        g,
        &[("x", &xv)],
        &[("w", &wv)],
        &ExportOptions::default(),
    ) else {
        return;
    };
    assert!(e < 1e-5, "{e:e}");

    let mut g = Graph::new("up3");
    let x = g.input("x", f32s(&[1, 2, 5, 5]));
    let w = g.param("w", f32s(&[2, 3, 3, 3]));
    let y = g.conv_transpose2d(x, w, [3, 3], [2, 2], [1, 1], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    let (xv, wv) = (ramp(50, 4), ramp(54, 9));
    let Some(e) = check(
        "conv_transpose 3x3 s2 p1",
        g,
        &[("x", &xv)],
        &[("w", &wv)],
        &ExportOptions::default(),
    ) else {
        return;
    };
    assert!(e < 1e-5, "{e:e}");
}

#[test]
fn pooling_resizing_and_shape_ops_match() {
    let xv = ramp(2 * 3 * 8 * 6, 6);
    for (name, kind, k, s, p) in [
        ("avg 2x2", ReduceOp::Mean, 2, 2, 0),
        (
            "avg 3x3 pad 1 (padding not counted)",
            ReduceOp::Mean,
            3,
            1,
            1,
        ),
        ("max 3x3 s2 pad 1", ReduceOp::Max, 3, 2, 1),
        ("sum 2x2", ReduceOp::Sum, 2, 2, 0),
    ] {
        let mut g = Graph::new("pool");
        let x = g.input("x", f32s(&[2, 3, 8, 6]));
        let y = g.pool2d(x, kind, [k, k], [s, s], [p, p]);
        g.set_outputs(vec![y]);
        let Some(e) = check(name, g, &[("x", &xv)], &[], &ExportOptions::default()) else {
            return;
        };
        assert!(e < 1e-6, "{name}: {e:e}");
    }

    let mut g = Graph::new("shapes");
    let x = g.input("x", f32s(&[2, 3, 8, 6]));
    let up = g.add_node(Op::ResizeNearest2x, vec![x], f32s(&[2, 3, 16, 12]));
    let pooled = g.pool2d(up, ReduceOp::Mean, [2, 2], [2, 2], [0, 0]);
    let cat = g.concat(vec![x, pooled, x], 1, f32s(&[2, 9, 8, 6]));
    let t = g.add_node(
        Op::Transpose {
            perm: vec![0, 2, 3, 1],
        },
        vec![cat],
        f32s(&[2, 8, 6, 9]),
    );
    let c = g.add_node(
        Op::Clamp {
            min: -0.5,
            max: 0.75,
        },
        vec![t],
        f32s(&[2, 8, 6, 9]),
    );
    let r = g.reshape(c, vec![2, 8 * 6 * 9], f32s(&[2, 432]));
    g.set_outputs(vec![r, up]);
    let Some(e) = check(
        "resize, concat, transpose, clamp, reshape",
        g,
        &[("x", &xv)],
        &[],
        &ExportOptions::default(),
    ) else {
        return;
    };
    assert_eq!(e, 0.0, "data movement is exact");
}

#[test]
fn activations_and_broadcasting_binaries_match() {
    let xv = ramp(3 * 4 * 5, 8);
    let bv = ramp(4, 2);
    for act in [
        Activation::Relu,
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::Gelu,
        Activation::Silu,
    ] {
        let mut g = Graph::new("act");
        let x = g.input("x", f32s(&[3, 4, 5]));
        let y = g.activation(act, x, f32s(&[3, 4, 5]));
        g.set_outputs(vec![y]);
        let Some(e) = check(
            &format!("{act:?}"),
            g,
            &[("x", &xv)],
            &[],
            &ExportOptions::default(),
        ) else {
            return;
        };
        assert!(e < 1e-6, "{act:?}: {e:e}");
    }
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Max,
    ] {
        let mut g = Graph::new("bin");
        let x = g.input("x", f32s(&[3, 4, 5]));
        let b = g.param("b", f32s(&[4, 1]));
        let y = g.binary(op, x, b, f32s(&[3, 4, 5]));
        g.set_outputs(vec![y]);
        let Some(e) = check(
            &format!("{op:?} broadcast"),
            g,
            &[("x", &xv)],
            &[("b", &bv)],
            &ExportOptions::default(),
        ) else {
            return;
        };
        assert!(e < 1e-6, "{op:?}: {e:e}");
    }
}

/// A small U-Net of the shape image networks use — encoder, pooled middle,
/// upsampled decoder with a skip — with weights inline: one file that runs.
#[test]
fn a_small_unet_matches_with_weights_inline() {
    let (c, h, w) = (3, 16, 16);
    let mut g = Graph::new("unet");
    let x = g.input("x", f32s(&[1, c, h, w]));
    let mut params: Vec<(String, Vec<f32>)> = Vec::new();
    let mut conv = |g: &mut Graph, input, ci: usize, co: usize, name: &str| {
        let wt = g.param(name, f32s(&[co, ci, 3, 3]));
        params.push((
            name.to_string(),
            ramp(co * ci * 9, name.len())
                .iter()
                .map(|v| v * 0.2)
                .collect(),
        ));
        let y = g.conv2d(input, wt, [3, 3], [1, 1], [1, 1], [1, 1], 1);
        let s = g.node(y).shape.clone();
        g.activation(Activation::Relu, y, s)
    };
    let e0 = conv(&mut g, x, c, 8, "enc0");
    let p = g.pool2d(e0, ReduceOp::Mean, [2, 2], [2, 2], [0, 0]);
    let mid = conv(&mut g, p, 8, 8, "middle");
    let up = g.add_node(Op::ResizeNearest2x, vec![mid], f32s(&[1, 8, h, w]));
    let cat = g.concat(vec![up, e0], 1, f32s(&[1, 16, h, w]));
    let d = conv(&mut g, cat, 16, 8, "dec");
    let wt = g.param("head", f32s(&[c, 8, 1, 1]));
    params.push((
        "head".into(),
        ramp(c * 8, 1).iter().map(|v| v * 0.1).collect(),
    ));
    let head = g.conv2d(d, wt, [1, 1], [1, 1], [0, 0], [1, 1], 1);
    let y = g.binary(BinaryOp::Add, head, x, f32s(&[1, c, h, w]));
    g.set_outputs(vec![y]);

    let opts = ExportOptions {
        weights: WeightStorage::Inline,
        ..Default::default()
    };
    let m = export_wgsl(&g, &as_refs(&params), &opts).unwrap();
    assert!(
        m.weights.is_empty() && m.wgsl.contains("const rlx_weights"),
        "weights in the source"
    );
    // Lifetimes reuse the arena: less than every tensor laid end to end.
    let every: usize = g
        .nodes()
        .iter()
        .filter(|n| !matches!(n.op, Op::Param { .. }))
        .map(|n| {
            n.shape
                .dims()
                .iter()
                .map(|d| {
                    if let rlx_ir::Dim::Static(k) = d {
                        *k
                    } else {
                        0
                    }
                })
                .product::<usize>()
        })
        .sum();
    assert!(
        m.arena_len < every,
        "arena {} floats, every tensor {every}",
        m.arena_len
    );
    // llvmpipe takes over 15 minutes to compile that many constants.
    if software_adapter() {
        eprintln!("skipping the run: a software adapter");
        return;
    }
    let xv = ramp(c * h * w, 4);
    let Some(e) = check(
        "unet, inline weights",
        g,
        &[("x", &xv)],
        &as_refs(&params),
        &opts,
    ) else {
        return;
    };
    assert!(e < 1e-5, "{e:e}");
}

#[test]
fn what_it_cannot_export_it_says() {
    let mut g = Graph::new("mm");
    let a = g.input("a", f32s(&[4, 4]));
    let b = g.param("b", f32s(&[4, 4]));
    let y = g.matmul(a, b, f32s(&[4, 4]));
    g.set_outputs(vec![y]);
    let e = export_wgsl(&g, &[("b", &[0.0; 16])], &ExportOptions::default()).unwrap_err();
    assert!(matches!(e, ExportError::Unsupported { .. }), "{e}");

    let mut g = Graph::new("w");
    let x = g.input("x", f32s(&[1, 1, 4, 4]));
    let w = g.param("w", f32s(&[1, 1, 3, 3]));
    let y = g.conv2d(x, w, [3, 3], [1, 1], [1, 1], [1, 1], 1);
    g.set_outputs(vec![y]);
    let e = export_wgsl(&g, &[("w", &[0.0; 8])], &ExportOptions::default()).unwrap_err();
    assert_eq!(
        e,
        ExportError::Weights {
            name: "w".into(),
            expected: 9,
            got: Some(8)
        }
    );
}

#[test]
fn the_manifest_says_how_to_run_it() {
    let (g, params) = conv_case(4, 6, 3, 1, 1, 1, 1, true);
    let m = export_wgsl(&g, &as_refs(&params), &ExportOptions::default()).unwrap();
    let j = m.manifest_json();
    for key in [
        "\"format\": \"rlx-shader/1\"",
        "\"weights_len\": 222",
        "\"name\":\"x\"",
        "\"entry\":\"rlx_n",
    ] {
        assert!(j.contains(key), "{key} in\n{j}");
    }
    assert_eq!(m.weights.len(), 6 * 4 * 9 + 6);
}

/// One export at the largest size runs at smaller ones through the size
/// uniform, and matches the CPU backend on a graph built at each.
#[test]
fn a_dynamic_size_export_runs_at_every_smaller_size() {
    let build = |h: usize, w: usize| {
        let mut g = Graph::new("unet_dyn");
        let x = g.input("x", f32s(&[1, 3, h, w]));
        let conv = |g: &mut Graph, input, ci: usize, co: usize, name: &str, k: usize| {
            let wt = g.param(name, f32s(&[co, ci, k, k]));
            let y = g.conv2d(input, wt, [k, k], [1, 1], [k / 2, k / 2], [1, 1], 1);
            let s = g.node(y).shape.clone();
            g.activation(Activation::Relu, y, s)
        };
        let e0 = conv(&mut g, x, 3, 8, "enc0", 3);
        let p = g.pool2d(e0, ReduceOp::Mean, [2, 2], [2, 2], [0, 0]);
        let m = conv(&mut g, p, 8, 8, "middle", 3);
        let up = g.add_node(Op::ResizeNearest2x, vec![m], f32s(&[1, 8, h, w]));
        let cat = g.concat(vec![up, e0], 1, f32s(&[1, 16, h, w]));
        let mx = g.pool2d(cat, ReduceOp::Max, [3, 3], [1, 1], [1, 1]);
        let head = conv(&mut g, mx, 16, 3, "head", 1);
        let b = g.param("bias", f32s(&[1, 3, 1, 1]));
        let y = g.binary(BinaryOp::Add, head, b, f32s(&[1, 3, h, w]));
        g.set_outputs(vec![y]);
        g
    };
    let params: Vec<(String, Vec<f32>)> = [
        ("enc0", 8 * 3 * 9),
        ("middle", 8 * 8 * 9),
        ("head", 3 * 16),
        ("bias", 3),
    ]
    .iter()
    .map(|&(n, len)| {
        (
            n.to_string(),
            ramp(len, n.len()).iter().map(|v| v * 0.2).collect(),
        )
    })
    .collect();
    let opts = ExportOptions {
        dynamic_size: true,
        ..Default::default()
    };
    let m = export_wgsl(&build(16, 16), &as_refs(&params), &opts).unwrap();
    validate(&m);
    assert_eq!(m.dynamic_size, Some([16, 16]));
    assert!(
        m.wgsl.contains("var<uniform> rlx_size") && m.manifest_json().contains("\"max\": [16, 16]")
    );
    for (w, h) in [(16, 16), (12, 10), (8, 6)] {
        let x = ramp(3 * h * w, w + h);
        let Some(gpu) = run_gpu_sized(&m, &[("x", &x)], Some([w as u32, h as u32])) else {
            return;
        };
        let cpu = run_cpu(build(h, w), &[("x", &x)], &as_refs(&params));
        let scale = cpu[0].iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        let worst = gpu[0]
            .iter()
            .zip(&cpu[0])
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0f32, f32::max);
        eprintln!("dynamic size {w}x{h}: worst relative difference {worst:.2e}");
        assert_eq!(gpu[0].len(), cpu[0].len());
        assert!(worst < 1e-5, "{w}x{h}: {worst:e}");
    }

    // What cannot follow a run-time size says so.
    let mut g = Graph::new("t");
    let x = g.input("x", f32s(&[1, 2, 4, 4]));
    let t = g.add_node(
        Op::Transpose {
            perm: vec![0, 1, 3, 2],
        },
        vec![x],
        f32s(&[1, 2, 4, 4]),
    );
    g.set_outputs(vec![t]);
    let e = export_wgsl(&g, &[], &opts).unwrap_err();
    assert!(matches!(e, ExportError::Attribute { .. }), "{e}");
}

/// A convolution, its per-channel bias and the activation after it are one
/// pass, and still the CPU backend's answer.
#[test]
fn conv_bias_activation_fuse_into_one_pass() {
    let mut g = Graph::new("fused");
    let x = g.input("x", f32s(&[1, 4, 9, 7]));
    let w = g.param("w", f32s(&[6, 4, 3, 3]));
    let b = g.param("b", f32s(&[1, 6, 1, 1]));
    let c = g.conv2d(x, w, [3, 3], [1, 1], [1, 1], [1, 1], 1);
    let y = g.binary(BinaryOp::Add, c, b, f32s(&[1, 6, 9, 7]));
    let y = g.activation(Activation::Silu, y, f32s(&[1, 6, 9, 7]));
    // A second layer reads the fused tensor.
    let w2 = g.param("w2", f32s(&[2, 6, 1, 1]));
    let z = g.conv2d(y, w2, [1, 1], [1, 1], [0, 0], [1, 1], 1);
    g.set_outputs(vec![z]);
    let (xv, wv, bv, w2v) = (ramp(4 * 63, 1), ramp(216, 2), ramp(6, 3), ramp(12, 4));
    let params: [(&str, &[f32]); 3] = [("w", &wv), ("b", &bv), ("w2", &w2v)];
    let m = export_wgsl(&g, &params, &ExportOptions::default()).unwrap();
    let ops: Vec<&str> = m.passes.iter().map(|p| p.op.as_str()).collect();
    assert_eq!(
        ops,
        ["Conv+bias+Activation(Silu)", "Conv"],
        "one pass for conv, bias and activation"
    );
    let Some(e) = check(
        "conv + bias + silu",
        g,
        &[("x", &xv)],
        &params,
        &ExportOptions::default(),
    ) else {
        return;
    };
    assert!(e < 1e-5, "{e:e}");
}

/// Tiled and per-element convolutions are the same convolution: the tiled
/// pass is what runs by default, and both match the CPU backend.
#[test]
fn tiled_and_plain_convolutions_agree() {
    for (k, c, o, h, w) in [(3, 5, 7, 13, 11), (1, 12, 4, 9, 9), (5, 3, 6, 10, 17)] {
        let mut g = Graph::new("tile");
        let x = g.input("x", f32s(&[2, c, h, w]));
        let wt = g.param("w", f32s(&[o, c, k, k]));
        let y = g.conv2d(x, wt, [k, k], [1, 1], [k / 2, k / 2], [1, 1], 1);
        g.set_outputs(vec![y]);
        let (xv, wv) = (ramp(2 * c * h * w, k), ramp(o * c * k * k, c));
        let params: [(&str, &[f32]); 1] = [("w", &wv)];
        let tiled = export_wgsl(&g, &params, &ExportOptions::default()).unwrap();
        assert!(
            tiled.wgsl.contains("var<workgroup>"),
            "{k}x{k}: the tiled kernel"
        );
        let plain_opts = ExportOptions {
            tiled_conv: false,
            ..Default::default()
        };
        let plain = export_wgsl(&g, &params, &plain_opts).unwrap();
        assert!(!plain.wgsl.contains("var<workgroup>"));
        validate(&tiled);
        let (Some(a), Some(b)) = (
            run_gpu(&tiled, &[("x", &xv)]),
            run_gpu(&plain, &[("x", &xv)]),
        ) else {
            return;
        };
        let worst = a[0]
            .iter()
            .zip(&b[0])
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-4,
            "{k}x{k} {c}->{o}: tiled against plain {worst:e}"
        );
        let Some(e) = check(
            &format!("tiled {k}x{k}"),
            g,
            &[("x", &xv)],
            &params,
            &ExportOptions::default(),
        ) else {
            return;
        };
        assert!(e < 1e-5, "{e:e}");
    }
}

/// The 16-bit tiled convolution is the 32-bit one to f16's precision, where
/// the device has `shader-f16`.
#[test]
fn f16_tiled_convolution_is_close() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    if !adapter.features().contains(wgpu::Features::SHADER_F16) {
        eprintln!("skipping: no shader-f16");
        return;
    }
    let (c, o, h, w) = (12, 16, 19, 23);
    let mut g = Graph::new("f16");
    let x = g.input("x", f32s(&[1, c, h, w]));
    let wt = g.param("w", f32s(&[o, c, 3, 3]));
    let b = g.param("b", f32s(&[1, o, 1, 1]));
    let y = g.conv2d(x, wt, [3, 3], [1, 1], [1, 1], [1, 1], 1);
    let y = g.binary(BinaryOp::Add, y, b, f32s(&[1, o, h, w]));
    let y = g.activation(Activation::Relu, y, f32s(&[1, o, h, w]));
    g.set_outputs(vec![y]);
    let xv = ramp(c * h * w, 1);
    let wv: Vec<f32> = ramp(o * c * 9, 2).iter().map(|v| v * 0.1).collect();
    let bv = ramp(o, 3);
    let params: [(&str, &[f32]); 2] = [("w", &wv), ("b", &bv)];
    let half = export_wgsl(
        &g,
        &params,
        &ExportOptions {
            f16: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(half.wgsl.starts_with("enable f16;"));
    let full = export_wgsl(&g, &params, &ExportOptions::default()).unwrap();
    F16.with(|f| f.set(true));
    let a = run_gpu(&half, &[("x", &xv)]);
    F16.with(|f| f.set(false));
    let (Some(a), Some(r)) = (a, run_gpu(&full, &[("x", &xv)])) else {
        return;
    };
    let scale = r[0].iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let worst = a[0]
        .iter()
        .zip(&r[0])
        .map(|(p, q)| (p - q).abs() / scale)
        .fold(0f32, f32::max);
    eprintln!("f16 against f32: worst relative difference {worst:.2e}");
    assert!(worst < 5e-3, "{worst:e}");
}

thread_local!(static F16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
