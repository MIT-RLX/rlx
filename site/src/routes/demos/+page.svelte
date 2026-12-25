<script lang="ts">
	import Meta from '#lib/Meta.svelte';
	import { resolve } from '$app/paths';
	import Gauge from '@lucide/svelte/icons/gauge';
	import MessageSquare from '@lucide/svelte/icons/message-square';
	import Network from '@lucide/svelte/icons/network';
	import Sigma from '@lucide/svelte/icons/sigma';
	import { onMount } from 'svelte';

	// The rlx-web pages, copied to demos/app/ by `just build-pages` (served
	// from crates/bindings/rlx-web/web/ by the dev server).
	const app = `${resolve('demos/')}app/`;

	type Need = 'webgpu' | 'webgl2' | 'any';

	const demos: {
		title: string;
		href: string;
		body: string;
		runs: string;
		need: Need;
		Icon: typeof Sigma;
	}[] = [
		{
			title: 'Forward & backward',
			href: `${app}index.html`,
			body: 'A two-layer MLP built as an RLX IR graph; the backward pass is the autodiff gradient graph. The same graphs run on every browser backend, and the page compares their results.',
			runs: 'CPU · WebGPU · WebGL2',
			need: 'any',
			Icon: Sigma
		},
		{
			title: 'Vision benchmark',
			href: `${app}vision-bench.html`,
			body: 'Classification models trained on CPU, WebGPU and WebGL2 side by side, with live loss and throughput charts.',
			runs: 'CPU · WebGPU · WebGL2',
			need: 'any',
			Icon: Gauge
		},
		{
			title: 'Tab cluster',
			href: `${app}cluster.html`,
			body: 'Every open tab is a data-parallel rank in a Web Worker. Tabs find each other over a BroadcastChannel, other devices join over WebRTC, and gradients are averaged each step.',
			runs: 'CPU · WebGPU · WebGL2, across tabs and devices',
			need: 'any',
			Icon: Network
		},
		{
			title: 'Qwen3.5 chat',
			href: `${app}qwen/chat.html`,
			body: 'Qwen3.5 running in the browser through rlx-models-web. Weights stream from the Hugging Face Hub on first use.',
			runs: 'WebGPU · WebGL2',
			need: 'webgpu',
			Icon: MessageSquare
		}
	];

	let support = $state<{ webgpu: boolean; webgl2: boolean } | null>(null);

	onMount(async () => {
		let webgpu = false;
		try {
			const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
			webgpu = !!(gpu && (await gpu.requestAdapter()));
		} catch {
			webgpu = false;
		}
		const webgl2 = !!document.createElement('canvas').getContext('webgl2');
		support = { webgpu, webgl2 };
	});

	function status(need: Need): { text: string; cls: string } | null {
		if (!support) return null;
		if (need === 'webgpu' && !support.webgpu)
			return support.webgl2
				? { text: 'No WebGPU here; runs on WebGL2, slower', cls: 'warn' }
				: { text: 'Needs WebGPU or WebGL2', cls: 'err' };
		const gpu = [support.webgpu && 'WebGPU', support.webgl2 && 'WebGL2'].filter(Boolean);
		return gpu.length
			? { text: `Ready: CPU + ${gpu.join(' + ')}`, cls: 'ok' }
			: { text: 'Ready: CPU only', cls: 'warn' };
	}

	const cards = $derived(demos.map((d) => ({ ...d, s: status(d.need) })));
</script>

<Meta
	title="Demos · RLX"
	description="RLX running in the browser: autodiff, training benchmarks, multi-tab data-parallel training and a Qwen3.5 chat, all from one WebAssembly bundle."
/>

<main class="wrap">
	<h1>Demos</h1>
	<p class="lede-left">
		RLX compiled to WebAssembly, running entirely in your browser: the same IR, fusion passes and
		autodiff that target native GPUs, with WebGPU and WebGL2 as backends. Nothing runs on a server.
	</p>

	<div class="grid">
		{#each cards as { s, ...d } (d.href)}
			<a class="card demo" href={d.href} data-sveltekit-reload>
				<span class="card-icon"><d.Icon size={20} aria-hidden="true" /></span>
				<h3>{d.title}</h3>
				<p>{d.body}</p>
				<p class="runs">{d.runs}</p>
				{#if s}<p class="support {s.cls}">{s.text}</p>{/if}
			</a>
		{/each}
	</div>

	<p class="lede-left">
		Source: <a href="https://github.com/MIT-RLX/rlx/tree/main/crates/bindings/rlx-web"
			>crates/bindings/rlx-web</a
		>. Run locally with <code>just serve-web</code>.
	</p>
</main>
