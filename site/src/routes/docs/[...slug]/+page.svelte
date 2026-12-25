<script lang="ts">
	import Meta from '#lib/Meta.svelte';
	import GithubIcon from '#lib/GithubIcon.svelte';
	import { theme } from '#lib/theme.svelte.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();

	const toc = $derived(data.doc.headings.filter((h) => h.depth === 2 || h.depth === 3));

	// Only the two docs with diagrams pay for mermaid, and only in the browser.
	// Re-rendered from the kept source when the resolved theme changes.
	$effect(() => {
		if (!data.doc.hasMermaid) return;
		const dark = theme.resolved === 'dark';
		import('mermaid').then(({ default: mermaid }) => {
			const nodes = document.querySelectorAll<HTMLElement>('pre.mermaid');
			for (const el of nodes) {
				el.dataset.src ??= el.textContent ?? '';
				el.removeAttribute('data-processed');
				el.textContent = el.dataset.src;
			}
			mermaid.initialize({ startOnLoad: false, theme: dark ? 'dark' : 'default' });
			mermaid.run({ nodes: [...nodes] });
		});
	});
</script>

<Meta title="{data.doc.title} · RLX docs" description={data.doc.description} />

<article class="prose">
	{@html data.doc.html}
	<p class="edit"><a href={data.source}><GithubIcon size={14} /> View source on GitHub</a></p>
</article>

{#if toc.length > 2}
	<nav class="toc" aria-label="On this page">
		<h4>On this page</h4>
		<ul>
			{#each toc as h (h.id)}
				<li class="d{h.depth}"><a href="#{h.id}">{h.text}</a></li>
			{/each}
		</ul>
	</nav>
{/if}
