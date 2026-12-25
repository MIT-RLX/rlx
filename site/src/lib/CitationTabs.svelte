<script lang="ts">
	import { resolve } from '$app/paths';
	import Check from '@lucide/svelte/icons/check';
	import Copy from '@lucide/svelte/icons/copy';
	import Download from '@lucide/svelte/icons/download';
	import { citations } from './citation.ts';

	let active = $state(citations[0].id);
	let copied = $state(false);
	const current = $derived(citations.find((c) => c.id === active)!);

	// Styled formats copy as rich text too, so italics survive a paste into a
	// word processor; plain text is always there for everything else.
	async function copy() {
		const c = current;
		try {
			if (!c.code && 'ClipboardItem' in window) {
				await navigator.clipboard.write([
					new ClipboardItem({
						'text/plain': new Blob([c.text], { type: 'text/plain' }),
						'text/html': new Blob([c.html], { type: 'text/html' })
					})
				]);
			} else await navigator.clipboard.writeText(c.text);
		} catch {
			await navigator.clipboard.writeText(c.text);
		}
		copied = true;
		setTimeout(() => (copied = false), 1500);
	}

	// Arrow keys move between tabs, as the ARIA tabs pattern expects.
	function onKey(e: KeyboardEvent) {
		const i = citations.findIndex((c) => c.id === active);
		const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
		if (!step) return;
		e.preventDefault();
		active = citations[(i + step + citations.length) % citations.length].id;
		document.getElementById(`cite-tab-${active}`)?.focus();
	}
</script>

<div class="cite">
	<div class="cite-tabs" role="tablist" aria-label="Citation format" tabindex="-1" onkeydown={onKey}>
		{#each citations as c (c.id)}
			<button
				id="cite-tab-{c.id}"
				type="button"
				role="tab"
				aria-selected={active === c.id}
				aria-controls="cite-panel"
				tabindex={active === c.id ? 0 : -1}
				onclick={() => (active = c.id)}>{c.label}</button
			>
		{/each}
	</div>
	<div id="cite-panel" class="cite-panel" role="tabpanel" aria-labelledby="cite-tab-{active}">
		<button class="cite-copy" type="button" onclick={copy}>
			{#if copied}<Check size={14} aria-hidden="true" /> Copied{:else}<Copy
					size={14}
					aria-hidden="true"
				/> Copy{/if}
		</button>
		{#if current.code}
			<pre><code>{@html current.html}</code></pre>
		{:else}
			<p class="cite-styled">{@html current.html}</p>
		{/if}
	</div>
	<p class="cite-files">
		<a href={`${resolve('/')}rlx.bib`} download><Download size={15} aria-hidden="true" /> rlx.bib</a>
		<a href={`${resolve('/')}rlx.ris`} download><Download size={15} aria-hidden="true" /> rlx.ris</a>
		<span>Import into Zotero, Mendeley, EndNote or a LaTeX project.</span>
	</p>
</div>
