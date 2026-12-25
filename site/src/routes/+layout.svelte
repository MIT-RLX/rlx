<script lang="ts">
	import GithubIcon from '#lib/GithubIcon.svelte';
	import Search from '#lib/Search.svelte';
	import ThemeSwitch from '#lib/ThemeSwitch.svelte';
	import BookOpen from '@lucide/svelte/icons/book-open';
	import FileText from '@lucide/svelte/icons/file-text';
	import Play from '@lucide/svelte/icons/play';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import '../app.css';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	const inDocs = $derived(page.url.pathname.startsWith(resolve('docs/')));
	const inDemos = $derived(page.url.pathname.startsWith(resolve('demos/')));
</script>

<header class="topbar">
	<a class="brand" href={resolve('/')}>
		<img src={`${resolve('/')}favicon.svg`} alt="" width="26" height="26" />RLX
	</a>
	<div class="topbar-end">
		<Search />
		<nav>
			<a href={resolve('docs/')} aria-current={inDocs ? 'page' : undefined}>
				<BookOpen size={16} aria-hidden="true" /><span>Docs</span>
			</a>
			<a href={resolve('demos/')} aria-current={inDemos ? 'page' : undefined}>
				<Play size={16} aria-hidden="true" /><span>Demos</span>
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
