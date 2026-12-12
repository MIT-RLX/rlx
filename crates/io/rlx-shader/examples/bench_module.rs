// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Time an exported module, pass by pass, on this machine's GPU.
//!
//! ```sh
//! cargo run --release -p rlx-shader --example bench_module -- PREFIX [W H]
//! ```
//!
//! `PREFIX` names `PREFIX.wgsl`, `PREFIX.json` and `PREFIX.weights` as
//! `rlx-bake shader` writes them; `W H` is the size for a `dynamic_size`
//! export (its largest by default). Each pass is dispatched alone, 9 times
//! after a warm-up, and its median printed with the whole run's: GPU time
//! from timestamp queries where the adapter has them, else the wall time of
//! a submit and wait.

use wgpu::util::DeviceExt;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prefix = args.get(1).expect("PREFIX");
    let wgsl = std::fs::read_to_string(format!("{prefix}.wgsl")).expect("PREFIX.wgsl");
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{prefix}.json")).expect("PREFIX.json"),
    )
    .unwrap();
    let weights = std::fs::read(format!("{prefix}.weights")).unwrap_or_default();
    let max = manifest["dynamic_size"]["max"]
        .as_array()
        .map(|m| [m[0].as_u64().unwrap() as u32, m[1].as_u64().unwrap() as u32]);
    let size = match (args.get(2), args.get(3)) {
        (Some(w), Some(h)) => Some([w.parse::<u32>().unwrap(), h.parse::<u32>().unwrap()]),
        _ => max,
    };
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&Default::default())).expect("an adapter");
    let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        // Timestamps where there are, and f16 for an export that uses it.
        required_features: (adapter.features() & wgpu::Features::SHADER_F16)
            | if timestamps {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("a device");
    println!(
        "{} ({:?}), {}",
        adapter.get_info().name,
        adapter.get_info().backend,
        if timestamps {
            "GPU timestamps"
        } else {
            "wall time"
        }
    );
    let arena_len = manifest["arena_len"].as_u64().unwrap() as u64;
    let arena = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: arena_len * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let weights_buf = (!weights.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &weights,
            usage: wgpu::BufferUsages::STORAGE,
        })
    });
    let size_buf = size.map(|[w, h]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &[w.to_le_bytes(), h.to_le_bytes(), [0; 4], [0; 4]].concat(),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let storage = |read_only| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let mut layout = vec![entry(1, storage(false))];
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 1,
        resource: arena.as_entire_binding(),
    }];
    if let Some(w) = &weights_buf {
        layout.push(entry(0, storage(true)));
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: w.as_entire_binding(),
        });
    }
    if let Some(s) = &size_buf {
        layout.push(entry(
            2,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        ));
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: s.as_entire_binding(),
        });
    }
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let wg = manifest["workgroup_size"].as_u64().unwrap() as u32;
    let area = |inv: u32| -> u32 {
        match (size, max) {
            (Some([w, h]), Some([mw, mh])) => {
                ((inv as u64 * w as u64 * h as u64) / (mw as u64 * mh as u64)).max(1) as u32
            }
            _ => inv,
        }
    };
    let passes: Vec<(String, String, wgpu::ComputePipeline, u32)> = manifest["passes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let e = p["entry"].as_str().unwrap().to_string();
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pl),
                module: &module,
                entry_point: Some(&e),
                compilation_options: Default::default(),
                cache: None,
            });
            (
                e,
                p["op"].as_str().unwrap().to_string(),
                pipe,
                area(p["invocations"].as_u64().unwrap() as u32),
            )
        })
        .collect();
    let query = timestamps.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let period = queue.get_timestamp_period() as f64;
    // Milliseconds for `which` passes, dispatched in one compute pass.
    let time = |which: &[usize]| -> f64 {
        let t = std::time::Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: query.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            cp.set_bind_group(0, &bg, &[]);
            for &k in which {
                let (_, _, pipe, inv) = &passes[k];
                let groups = inv.div_ceil(wg).max(1);
                let gx = groups.min(65535);
                cp.set_pipeline(pipe);
                cp.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
            }
        }
        if let Some(q) = &query {
            enc.resolve_query_set(q, 0..2, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, 16);
        }
        queue.submit([enc.finish()]);
        if query.is_some() {
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if query.is_some() {
            let b = read.slice(..).get_mapped_range().unwrap().to_vec();
            read.unmap();
            let (a, z) = (
                u64::from_le_bytes(b[0..8].try_into().unwrap()),
                u64::from_le_bytes(b[8..16].try_into().unwrap()),
            );
            z.saturating_sub(a) as f64 * period / 1e6
        } else {
            t.elapsed().as_secs_f64() * 1000.0
        }
    };
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let all: Vec<usize> = (0..passes.len()).collect();
    time(&all);
    println!("{:<6}{:<34}{:>12}{:>10}", "pass", "op", "invocations", "ms");
    let mut sum = 0.0;
    for k in 0..passes.len() {
        let ms = median((0..9).map(|_| time(&[k])).collect());
        sum += ms;
        println!("{:<6}{:<34}{:>12}{:>10.3}", k, passes[k].1, passes[k].3, ms);
    }
    let whole = median((0..9).map(|_| time(&all)).collect());
    println!(
        "sum of passes {sum:.3} ms, all in one compute pass {whole:.3} ms, at {:?}",
        size
    );
}
