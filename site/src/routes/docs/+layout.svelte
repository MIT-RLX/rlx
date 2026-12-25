<script lang="ts">
	import { page } from '$app/state';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import Braces from '@lucide/svelte/icons/braces';
	import Gauge from '@lucide/svelte/icons/gauge';
	import House from '@lucide/svelte/icons/house';
	import Menu from '@lucide/svelte/icons/menu';
	import Scale from '@lucide/svelte/icons/scale';
	import X from '@lucide/svelte/icons/x';
	import type { LayoutProps } from './$types';

	let { data, children }: LayoutProps = $props();
	let open = $state(false);

	const groupIcons: Record<string, typeof BookOpen> = {
		Guides: BookOpen,
		'Decision records': Scale,
		Benchmarks: Gauge
	};
	const groups = $derived(data.nav.map((g) => ({ ...g, Icon: groupIcons[g.name] ?? BookOpen })));
</script>

<svelte:window onkeydown={(e) => e.key === 'Escape' && (open = false)} />

<div class="docs">
	<button
		class="sidebar-toggle"
		type="button"
		onclick={() => (open = true)}
		aria-expanded={open}
		aria-controls="docs-sidebar"
	>
		<Menu size={16} aria-hidden="true" /> Contents
	</button>
	<aside id="docs-sidebar" class={['sidebar', { open }]}>
		<!-- Phones: the list opens as a full-screen sheet with its own header. -->
		<div class="sheet-head">
			<span>Contents</span>
			<button type="button" onclick={() => (open = false)} aria-label="Close contents">
				<X size={22} aria-hidden="true" />
			</button>
		</div>
		<a
			class="sidebar-home"
			href={data.home}
			aria-current={page.url.pathname === data.home ? 'page' : undefined}
			onclick={() => (open = false)}><House size={15} aria-hidden="true" /> Overview</a
		>
		<a class="sidebar-home" href="https://docs.rs/rlx"
			><Braces size={15} aria-hidden="true" /> API reference (docs.rs)</a
		>
		{#each groups as group (group.name)}
			<h4><group.Icon size={14} aria-hidden="true" /> {group.name}</h4>
			<ul>
				{#each group.entries as entry (entry.slug)}
					<li>
						<a
							href={entry.href}
							aria-current={page.url.pathname === entry.href ? 'page' : undefined}
							onclick={() => (open = false)}>{entry.title}</a
						>
					</li>
				{/each}
			</ul>
		{/each}
	</aside>
	{@render children()}
</div>
