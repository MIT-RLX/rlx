<script lang="ts">
	import GithubIcon from '#lib/GithubIcon.svelte';
	import Search from '#lib/Search.svelte';
	import ThemeSwitch from '#lib/ThemeSwitch.svelte';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import Braces from '@lucide/svelte/icons/braces';
	import FileText from '@lucide/svelte/icons/file-text';
	import Menu from '@lucide/svelte/icons/menu';
	import Play from '@lucide/svelte/icons/play';
	import X from '@lucide/svelte/icons/x';
	import { afterNavigate } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import '../app.css';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	const inDocs = $derived(page.url.pathname.startsWith(resolve('docs/')));
	const inDemos = $derived(page.url.pathname.startsWith(resolve('demos/')));

	// Phones: the links and theme switch fold into a menu under the bar.
	let menuOpen = $state(false);
	let header: HTMLElement;
	afterNavigate(() => (menuOpen = false));
	function onWindowClick(e: MouseEvent) {
		if (menuOpen && !header.contains(e.target as Node)) menuOpen = false;
	}
</script>

<svelte:window
	onclick={onWindowClick}
	onkeydown={(e) => e.key === 'Escape' && (menuOpen = false)}
/>

<header class="topbar" bind:this={header}>
	<a class="brand" href={resolve('/')}>
		<img src={`${resolve('/')}favicon.svg`} alt="" width="26" height="26" /><span>RLX</span>
	</a>
	<div class="topbar-end">
		<Search />
		<button
			class="menu-button"
			type="button"
			aria-expanded={menuOpen}
			aria-controls="topbar-menu"
			aria-label={menuOpen ? 'Close menu' : 'Open menu'}
			onclick={() => (menuOpen = !menuOpen)}
		>
			{#if menuOpen}<X size={22} aria-hidden="true" />{:else}<Menu size={22} aria-hidden="true" />{/if}
		</button>
		<div id="topbar-menu" class={['topbar-menu', { open: menuOpen }]}>
			<nav>
				<a href={resolve('docs/')} aria-current={inDocs ? 'page' : undefined}>
					<BookOpen size={16} aria-hidden="true" /><span>Docs</span>
				</a>
				<a href={resolve('demos/')} aria-current={inDemos ? 'page' : undefined}>
					<Play size={16} aria-hidden="true" /><span>Demos</span>
				</a>
				<a href="https://docs.rs/rlx" title="API reference on docs.rs">
					<Braces size={16} aria-hidden="true" /><span>API</span>
				</a>
				<a href="https://arxiv.org/abs/2609.37916">
					<FileText size={16} aria-hidden="true" /><span>Paper</span>
				</a>
				<a href="https://github.com/MIT-RLX/rlx">
					<GithubIcon /><span>GitHub</span>
				</a>
			</nav>
			<ThemeSwitch />
		</div>
	</div>
</header>

{@render children()}

<footer class="footer">
	<p>
		RLX is developed by Eugene Hauptmann and Nataliya Kosmyna (<a href="https://github.com/MIT-RLX"
			>MIT-RLX</a
		>) and
		<a href="https://github.com/MIT-RLX/rlx/graphs/contributors">the RLX contributors</a>. Licensed
		MIT OR Apache-2.0.
	</p>
</footer>
