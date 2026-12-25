<script lang="ts">
	import Meta from '#lib/Meta.svelte';
	import archDark from '../../../docs/assets/architecture-dark.svg';
	import archLight from '../../../docs/assets/architecture-light.svg';
	import CitationTabs from '#lib/CitationTabs.svelte';
	import { resolve } from '$app/paths';
	import ArrowRight from '@lucide/svelte/icons/arrow-right';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import Languages from '@lucide/svelte/icons/languages';
	import Layers from '@lucide/svelte/icons/layers';
	import PackageOpen from '@lucide/svelte/icons/package-open';
	import Play from '@lucide/svelte/icons/play';
	import Puzzle from '@lucide/svelte/icons/puzzle';
	import Rocket from '@lucide/svelte/icons/rocket';
	import TrendingDown from '@lucide/svelte/icons/trending-down';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const highlights = [
		{
			title: 'One IR, every backend',
			body: 'Native kernels per target, with a portable fallback for any op a backend has not wired yet, and a report of which path each op took.',
			doc: 'kernel-dispatch',
			Icon: Layers
		},
		{
			title: 'Training, not only inference',
			body: 'Reverse- and forward-mode autodiff, vmap, optimizers from Adam to Muon and SOAP, quantization-aware training, and data / tensor / expert-parallel training across machines.',
			doc: 'distributed',
			Icon: TrendingDown
		},
		{
			title: 'Bring your model',
			body: 'Import from PyTorch (torch.export), ONNX, GGUF and safetensors; every llama.cpp quantization scheme, FP8 / FP6 / FP4 GEMM and INT8 / INT4.',
			doc: 'gguf-backend-paths',
			Icon: PackageOpen
		},
		{
			title: 'Deploy anywhere',
			body: 'Offline bake to a single *.rlx, .rlxp packages, StableHLO / IREE export, SystemVerilog for FPGAs, no_std for MCUs, and WebAssembly for the browser.',
			doc: 'rlxp',
			Icon: Rocket
		},
		{
			title: 'Every language',
			body: 'The same API in Python, JavaScript, Swift and 20+ more, generated from one source.',
			doc: 'bindings',
			Icon: Languages
		},
		{
			title: 'Model-agnostic core',
			body: 'Model definitions live in the sibling rlx-models workspace; downstream crates extend RLX through seams, not core edits.',
			doc: 'extending',
			Icon: Puzzle
		}
	];

	const hardware: [string, string, string][] = [
		['cpu', 'NEON / AVX + Accelerate / OpenBLAS / MKL', 'every host'],
		['metal', 'Metal Performance Shaders + MSL', 'macOS, iOS, tvOS, visionOS'],
		['mlx', 'Apple MLX (vendored)', 'macOS, iOS, tvOS, visionOS'],
		['coreml', 'CoreML / Neural Engine', 'macOS, iOS, tvOS, visionOS'],
		['cuda', 'cuBLAS / cuDNN / NVRTC (optional NCCL)', 'Linux, Windows + NVIDIA'],
		['rocm', 'hipBLAS / MIOpen', 'Linux + AMD'],
		['mlx-cuda', "Apple MLX's CUDA backend", 'Linux + NVIDIA'],
		['oneapi', 'Intel oneAPI Level Zero (SPIR-V)', 'Linux + Intel GPU'],
		['tpu', 'libtpu PJRT plugin', 'Linux + Google Cloud TPU'],
		['vulkan', 'native Vulkan compute (ash + SPIR-V)', 'Linux, Windows (+ MoltenVK)'],
		['gpu', 'wgpu (Vulkan / DX12 / Metal / WebGPU)', 'cross-platform, browser'],
		['egpu', 'external GPU over USB4 / Thunderbolt', 'macOS']
	];

	const starts: [string, string][] = [
		['troubleshooting', 'Start here when something is wrong'],
		['status', 'Maturity of each backend and subsystem'],
		['op-coverage', 'Per-op × per-backend support matrix'],
		['backend-selection', 'Runtime device switching and cost-based picking'],
		['development', 'Contributor workflow, gates and conventions'],
		['adr', 'Architecture decision records']
	];

	const archAlt =
		'RLX architecture: model sources feed the compiler (HIR, MIR, LIR), which feeds the runtime; the runtime dispatches to CPU, Apple, NVIDIA, AMD, Intel, Google TPU, portable GPU and edge backends.';

	const doc = (slug: string) => `${resolve('docs/')}${slug}/`;
</script>

<Meta
	title="RLX: ML compiler and runtime in Rust"
	description="RLX is a machine-learning compiler and runtime for inference and training, written in Rust, with native kernels for CPUs, Apple Silicon, NVIDIA, AMD, Intel, TPU, the browser, MCUs and FPGAs."
/>

<main>
	<section class="hero">
		<p class="eyebrow">v{data.version} · MIT OR Apache-2.0 · IEEE HPEC 2026</p>
		<h1>A machine-learning compiler and runtime, written in Rust.</h1>
		<p class="lede">
			A small, serializable tensor IR with JAX-shaped transforms (<code>grad</code>,
			<code>jvp</code>, <code>hvp</code>, <code>vmap</code>) is legalized, fused and memory-planned,
			then run through native kernels on CPUs, Apple Silicon, NVIDIA, AMD, Intel, Google TPU,
			Qualcomm Hexagon, the browser, microcontrollers, FPGAs and the Cerebras WSE.
		</p>
		<div class="actions">
			<a class="button primary" href="#get-started">Get started <ArrowRight size={18} aria-hidden="true" /></a>
			<a class="button" href={resolve('docs/')}><BookOpen size={18} aria-hidden="true" /> Read the docs</a>
			<a class="button" href={resolve('demos/')}><Play size={18} aria-hidden="true" /> Try it in the browser</a>
		</div>
	</section>

	<section class="wrap">
		<div class="grid">
			{#each highlights as h (h.title)}
				<a class="card" href={doc(h.doc)}>
					<span class="card-icon"><h.Icon size={20} aria-hidden="true" /></span>
					<h3>{h.title}</h3>
					<p>{h.body}</p>
				</a>
			{/each}
		</div>
	</section>

	<section class="wrap" id="get-started">
		<h2>Get started</h2>
		<div class="two">
			<div>
				<h3>Install</h3>
				<pre><code class="hljs">{@html data.code.install}</code></pre>
				<p>
					<code>mlx</code> and <code>rocm</code> build from the git tree. Aggregates:
					<code>apple-silicon</code>, <code>nvidia</code>, <code>edge</code>, <code>all-cpu</code>.
				</p>
				<h3>Graph language</h3>
				<pre><code class="hljs">{@html data.code.dsl}</code></pre>
			</div>
			<div>
				<h3>Build, compile, run</h3>
				<pre><code class="hljs">{@html data.code.quickstart}</code></pre>
				<p>
					Mistakes are reported by name (<em>the graph has no input `X` (did you mean `x`?)</em>),
					as a panic from <code>run</code> or an <code>IoError</code> from <code>try_run</code>.
				</p>
			</div>
		</div>
	</section>

	<section class="wrap">
		<h2>Supported hardware</h2>
		<div class="table-scroll">
			<table class="hw">
				<thead><tr><th>Feature</th><th>Backend</th><th>Platforms</th></tr></thead>
				<tbody>
					{#each hardware as [feature, backend, platforms] (feature)}
						<tr><td><code>{feature}</code></td><td>{backend}</td><td>{platforms}</td></tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p>
			Per-backend support is generated from each backend's claim set; see
			<a href={doc('op-coverage')}>op coverage</a> and <a href={doc('status')}>status</a>.
			Standalone targets: <code>rlx-cortexm</code> and <code>rlx-mcu</code> (microcontrollers),
			<code>rlx-fpga</code>, <code>rlx-qnn</code> (Hexagon), <code>rlx-xdna</code> (Ryzen AI NPU),
			<code>rlx-webgl</code> and <code>rlx-cerebras</code>.
		</p>
	</section>

	<section class="wrap">
		<h2>Architecture</h2>
		<!-- Both variants ship; CSS shows the one matching the resolved theme. -->
		<div class="arch-scroll">
			<img class="arch theme-light" src={archLight} alt={archAlt} />
			<img class="arch theme-dark" src={archDark} alt={archAlt} />
		</div>
		<span class="arch-hint">Swipe sideways to see the whole diagram.</span>
		<p>
			Every op runs <strong>natively</strong> when the backend claims it, is
			<strong>lowered</strong> to portable primitives when it doesn't, or fails compile with a
			diagnostic. <code>RLX_DISPATCH_REPORT=1</code> prints which path each op kind took.
		</p>
	</section>

	<section class="wrap">
		<h2>Documentation</h2>
		<ul class="starts">
			{#each starts as [slug, blurb] (slug)}
				<li><a href={doc(slug)}>{slug}</a><span>{blurb}</span></li>
			{/each}
		</ul>
	</section>

	<section class="wrap">
		<h2>Citation</h2>
		<p>
			The design, IR and cross-backend benchmarks are described in the
			<a href="https://ieeexplore.ieee.org/document/11802156">IEEE HPEC 2026 paper</a>
			(<a href="https://arxiv.org/abs/2609.37916">arXiv:2609.37916</a>).
		</p>
		<CitationTabs />
	</section>
</main>
