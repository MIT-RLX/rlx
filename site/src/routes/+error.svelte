<script lang="ts">
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import House from '@lucide/svelte/icons/house';
	import RotateCcw from '@lucide/svelte/icons/rotate-ccw';
	import SearchX from '@lucide/svelte/icons/search-x';
	import ServerCrash from '@lucide/svelte/icons/server-crash';

	const notFound = $derived(page.status === 404);
	// A docs URL that doesn't exist is usually a renamed or removed doc.
	const inDocs = $derived(page.url.pathname.startsWith(resolve('docs/')));
</script>

<svelte:head>
	<title>{notFound ? 'Page not found' : 'Something went wrong'} · RLX</title>
	<meta name="robots" content="noindex" />
</svelte:head>

<main class="error-page">
	<span class="error-icon">
		{#if notFound}<SearchX size={40} aria-hidden="true" />{:else}<ServerCrash
				size={40}
				aria-hidden="true"
			/>{/if}
	</span>
	<p class="eyebrow">{page.status}</p>
	{#if notFound}
		<h1>Page not found</h1>
		<p class="lede">
			Nothing lives at <code>{page.url.pathname}</code>.
			{#if inDocs}The doc may have been renamed or removed; the docs index lists every page.{:else}It
				may have moved, or the link is mistyped.{/if}
		</p>
	{:else}
		<h1>Something went wrong</h1>
		<p class="lede">
			This page failed to load{page.error?.message ? ` (${page.error.message})` : ''}. Reloading
			usually fixes it; if it doesn't, please
			<a href="https://github.com/MIT-RLX/rlx/issues/new">open an issue</a>.
		</p>
	{/if}
	<div class="actions">
		{#if !notFound}
			<button class="button primary" type="button" onclick={() => location.reload()}>
				<RotateCcw size={18} aria-hidden="true" /> Reload
			</button>
		{/if}
		<a class={['button', { primary: notFound }]} href={resolve('/')}>
			<House size={18} aria-hidden="true" /> Home
		</a>
		<a class="button" href={resolve('docs/')}><BookOpen size={18} aria-hidden="true" /> Docs</a>
	</div>
</main>
