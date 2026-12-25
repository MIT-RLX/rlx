<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import SearchIcon from '@lucide/svelte/icons/search';
	import X from '@lucide/svelte/icons/x';
	import type MiniSearch from 'minisearch';
	import { tick } from 'svelte';

	interface Section {
		id: string;
		href: string;
		doc: string;
		heading: string;
		text: string;
	}
	interface Hit extends Section {
		terms: string[];
	}

	let dialog: HTMLDialogElement;
	let input = $state<HTMLInputElement>();
	let query = $state('');
	let active = $state(0);
	let status = $state<'idle' | 'loading' | 'ready' | 'error'>('idle');
	let index: MiniSearch<Section> | null = null;
	let hits = $state<Hit[]>([]);

	// ⌘K on macOS, Ctrl+K elsewhere; the hint shows whichever applies.
	const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform);

	// The index (built from docs/ at build time) and MiniSearch load on first open.
	async function load() {
		if (status !== 'idle') return;
		status = 'loading';
		try {
			const [{ default: MiniSearch }, sections] = await Promise.all([
				import('minisearch'),
				fetch(`${resolve('/')}search.json`).then((r) => r.json() as Promise<Section[]>)
			]);
			index = new MiniSearch<Section>({
				fields: ['heading', 'doc', 'text'],
				storeFields: ['href', 'doc', 'heading', 'text'],
				searchOptions: {
					boost: { heading: 3, doc: 2 },
					prefix: true,
					fuzzy: 0.2,
					combineWith: 'AND'
				}
			});
			index.addAll(sections);
			status = 'ready';
			run();
		} catch {
			status = 'error';
		}
	}

	function run() {
		active = 0;
		if (!index || !query.trim()) {
			hits = [];
			return;
		}
		hits = index
			.search(query)
			.slice(0, 20)
			.map((r) => ({ ...(r as unknown as Section), terms: r.terms }));
	}

	export async function open() {
		if (!dialog.open) dialog.showModal();
		load();
		await tick();
		input?.select();
	}

	function close() {
		dialog.close();
	}

	function onGlobalKey(e: KeyboardEvent) {
		const typing =
			e.target instanceof HTMLElement &&
			(e.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName));
		if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing)) {
			e.preventDefault();
			open();
		}
	}

	function onInputKey(e: KeyboardEvent) {
		if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
			e.preventDefault();
			if (!hits.length) return;
			active = (active + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length;
			document.getElementById(`search-hit-${active}`)?.scrollIntoView({ block: 'nearest' });
		} else if (e.key === 'Enter' && hits[active]) {
			e.preventDefault();
			close();
			goto(hits[active].href);
		}
	}

	const escapeHtml = (s: string) =>
		s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
	const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

	function mark(s: string, terms: string[]): string {
		const html = escapeHtml(s);
		if (!terms.length) return html;
		const re = new RegExp(`(${terms.map((t) => escapeRe(escapeHtml(t))).join('|')})`, 'gi');
		return html.replace(re, '<mark>$1</mark>');
	}

	/** About 160 characters of the section around its first matched term. */
	function snippet(hit: Hit): string {
		const text = hit.text;
		const lower = text.toLowerCase();
		const at = Math.min(
			...hit.terms.map((t) => lower.indexOf(t.toLowerCase())).filter((i) => i >= 0),
			text.length
		);
		const start = at === text.length ? 0 : Math.max(0, at - 60);
		const cut = text.slice(start, start + 160);
		return (start ? '…' : '') + mark(cut, hit.terms) + (start + 160 < text.length ? '…' : '');
	}
</script>

<svelte:window onkeydown={onGlobalKey} />

<button class="search-button" type="button" onclick={open} aria-label="Search the docs">
	<SearchIcon size={16} aria-hidden="true" />
	<span class="search-label">Search</span>
	<kbd>{mac ? '⌘' : 'Ctrl'} K</kbd>
</button>

<dialog
	bind:this={dialog}
	class="search-dialog"
	aria-label="Search the docs"
	onclick={(e) => e.target === dialog && close()}
>
	<div class="search-box">
		<div class="search-field">
			<SearchIcon size={18} aria-hidden="true" />
			<input
				bind:this={input}
				bind:value={query}
				oninput={run}
				onkeydown={onInputKey}
				type="search"
				placeholder="Search the docs: ops, backends, RLX_* variables…"
				autocomplete="off"
				spellcheck="false"
				role="combobox"
				aria-expanded={hits.length > 0}
				aria-controls="search-results"
				aria-activedescendant={hits.length ? `search-hit-${active}` : undefined}
			/>
			<button class="search-close" type="button" onclick={close} aria-label="Close search">
				<X size={18} aria-hidden="true" />
			</button>
		</div>

		<div class="search-body">
			{#if status === 'loading'}
				<p class="search-note">Loading the index…</p>
			{:else if status === 'error'}
				<p class="search-note">The search index failed to load. Reload the page to try again.</p>
			{:else if query.trim() && !hits.length}
				<p class="search-note">No results for “{query}”.</p>
			{:else if !query.trim()}
				<p class="search-note">
					Searches every doc, section by section. <kbd>↑</kbd> <kbd>↓</kbd> to move,
					<kbd>Enter</kbd> to open, <kbd>Esc</kbd> to close.
				</p>
			{/if}
			{#if hits.length}
				<ul id="search-results" role="listbox">
					{#each hits as hit, i (hit.id)}
						<li id="search-hit-{i}" role="option" aria-selected={i === active}>
							<a href={hit.href} onclick={close} onmousemove={() => (active = i)}>
								<span class="search-where">
									{@html mark(hit.doc, hit.terms)}{#if hit.heading}
										<span class="search-sep">›</span>{@html mark(hit.heading, hit.terms)}{/if}
								</span>
								<span class="search-snippet">{@html snippet(hit)}</span>
							</a>
						</li>
					{/each}
				</ul>
			{/if}
		</div>
	</div>
</dialog>
