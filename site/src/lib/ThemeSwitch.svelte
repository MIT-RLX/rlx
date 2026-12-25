<script lang="ts">
	import Monitor from '@lucide/svelte/icons/monitor';
	import Moon from '@lucide/svelte/icons/moon';
	import Sun from '@lucide/svelte/icons/sun';
	import { theme, type Theme } from './theme.svelte.ts';

	const options = [
		{ value: 'system', label: 'System theme', Icon: Monitor },
		{ value: 'light', label: 'Light theme', Icon: Sun },
		{ value: 'dark', label: 'Dark theme', Icon: Moon }
	] satisfies { value: Theme; label: string; Icon: typeof Sun }[];
</script>

<div class="theme-switch" role="group" aria-label="Theme">
	{#each options as { value, label, Icon } (value)}
		<button
			type="button"
			title={label}
			aria-label={label}
			aria-pressed={theme.choice === value}
			onclick={() => theme.set(value)}
		>
			<Icon size={16} aria-hidden="true" />
		</button>
	{/each}
</div>
