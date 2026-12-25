<!-- Title, description, canonical URL and link-preview (Open Graph / Twitter)
     tags for one page. -->
<script lang="ts">
	import { base } from '#lib/paths.ts';
	import { page } from '$app/state';

	let { title, description }: { title: string; description: string } = $props();

	// Paths carry the base path already; the site URL ends at it.
	const url = $derived(__SITE_URL__ + page.url.pathname.slice(base.length));
</script>

<svelte:head>
	<title>{title}</title>
	<meta name="description" content={description} />
	<link rel="canonical" href={url} />
	<meta property="og:type" content="website" />
	<meta property="og:site_name" content="RLX" />
	<meta property="og:title" content={title} />
	<meta property="og:description" content={description} />
	<meta property="og:url" content={url} />
	<meta property="og:image" content="{__SITE_URL__}/og.png" />
	<meta property="og:image:width" content="1200" />
	<meta property="og:image:height" content="630" />
	<meta name="twitter:card" content="summary_large_image" />
</svelte:head>
