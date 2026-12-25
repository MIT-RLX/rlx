// Facts read from the repo at build time, so the site never restates them.

import hljs from 'highlight.js/lib/common';

const cargo = Object.values(
	import.meta.glob('../../../../Cargo.toml', { query: '?raw', import: 'default', eager: true })
)[0] as string;

/** `[workspace.package] version`. */
export const version =
	/^\[workspace\.package\][^[]*?^version\s*=\s*"([^"]+)"/ms.exec(cargo)?.[1] ?? '';

export function highlight(code: string, language: string): string {
	return hljs.highlight(code.trim(), { language }).value;
}
