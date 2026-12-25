// Renders the repo's docs/**/*.md at build time. The markdown stays the single
// source: nothing is copied into the site package, and links are rewritten so a
// link that works on GitHub also works here.

import { resolve } from '$app/paths';
import GithubSlugger from 'github-slugger';
import hljs from 'highlight.js/lib/common';
import { Marked, type Tokens } from 'marked';
import { markedHighlight } from 'marked-highlight';

const REPO = 'https://github.com/MIT-RLX/rlx';

// Keys look like `../../../../docs/adr/README.md`; normalize to `adr/README.md`.
const raw = import.meta.glob('../../../../docs/**/*.md', {
	query: '?raw',
	import: 'default',
	eager: true
}) as Record<string, string>;

const sources = new Map<string, string>(
	Object.entries(raw).map(([key, text]) => [key.replace(/^.*?\/docs\//, ''), text])
);

export interface Heading {
	depth: number;
	text: string;
	id: string;
}

export interface Doc {
	/** Route slug: `''` for docs/README.md, `adr` for docs/adr/README.md. */
	slug: string;
	/** Path under docs/, e.g. `adr/0001-empty-prelude.md`. */
	file: string;
	title: string;
	html: string;
	headings: Heading[];
	hasMermaid: boolean;
	/** The first paragraph as plain text, cut near 160 characters (meta description). */
	description: string;
}

function slugOf(file: string): string {
	return file.replace(/(^|\/)README\.md$/, '').replace(/\.md$/, '');
}

const bySlug = new Map<string, string>([...sources.keys()].map((f) => [slugOf(f), f]));

export function docHref(slug: string): string {
	return resolve(slug ? `docs/${slug}/` : 'docs/');
}

/** `a/b/../c` → `a/c`; returns null if the path climbs above the repo root. */
function normalize(path: string): string | null {
	const out: string[] = [];
	for (const part of path.split('/')) {
		if (part === '' || part === '.') continue;
		if (part === '..') {
			if (!out.length) return null;
			out.pop();
		} else out.push(part);
	}
	return out.join('/');
}

/** Rewrite a link written relative to `docs/<file>` (as GitHub resolves it). */
function rewrite(href: string, file: string): string {
	if (/^([a-z][a-z0-9+.-]*:|\/\/|#)/i.test(href)) return href;
	const hash = href.indexOf('#');
	const path = hash < 0 ? href : href.slice(0, hash);
	const fragment = hash < 0 ? '' : href.slice(hash);
	const dir = file.includes('/') ? file.slice(0, file.lastIndexOf('/')) : '';
	const repoPath = normalize(`docs/${dir}/${path}`);
	if (repoPath === null) return href;

	if (repoPath === 'docs' || repoPath.startsWith('docs/')) {
		const inDocs = repoPath.slice('docs/'.length);
		if (sources.has(inDocs)) return docHref(slugOf(inDocs)) + fragment;
		const readme = inDocs ? `${inDocs}/README.md` : 'README.md';
		if (sources.has(readme)) return docHref(slugOf(readme)) + fragment;
	}
	// Anything outside docs/ (crates, top-level files) lives on GitHub;
	// GitHub redirects blob → tree for directories.
	return `${REPO}/blob/main/${repoPath}${fragment}`;
}

function decode(html: string): string {
	return html
		.replace(/&lt;/g, '<')
		.replace(/&gt;/g, '>')
		.replace(/&quot;/g, '"')
		.replace(/&#39;/g, "'")
		.replace(/&amp;/g, '&');
}

function describe(md: string, title: string): string {
	const para = new Marked().lexer(md).find((t) => t.type === 'paragraph');
	const text = para ? plainText(para.raw) : '';
	if (!text) return `${title}: RLX documentation.`;
	if (text.length <= 160) return text;
	const cut = text.slice(0, 157);
	return `${cut.slice(0, cut.lastIndexOf(' '))}…`;
}

function render(file: string, text: string): Doc {
	const slugger = new GithubSlugger();
	const headings: Heading[] = [];
	let hasMermaid = false;

	const marked = new Marked(
		markedHighlight({
			emptyLangClass: 'hljs',
			langPrefix: 'hljs language-',
			highlight(code, lang) {
				// Left as source; the `code` renderer below hands it to mermaid.
				if (lang === 'mermaid') return code;
				const language = hljs.getLanguage(lang) ? lang : 'plaintext';
				return hljs.highlight(code, { language }).value;
			}
		}),
		{
			gfm: true,
			walkTokens(token) {
				if (token.type === 'link' || token.type === 'image') {
					token.href = rewrite(token.href, file);
				}
			},
			renderer: {
				heading({ tokens, depth }: Tokens.Heading) {
					// GitHub slugs the rendered text, so emphasis and code marks are gone.
					const inner = this.parser.parseInline(tokens);
					const plain = decode(inner.replace(/<[^>]+>/g, ''));
					const id = slugger.slug(plain);
					headings.push({ depth, text: plain, id });
					return `<h${depth} id="${id}"><a class="anchor" href="#${id}" aria-hidden="true">#</a>${inner}</h${depth}>\n`;
				},
				code({ text, lang }: Tokens.Code) {
					if (lang !== 'mermaid') return false;
					hasMermaid = true;
					const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;');
					return `<pre class="mermaid">${escaped}</pre>\n`;
				}
			}
		}
	);

	const html = marked.parse(text, { async: false });
	const h1 = headings.find((h) => h.depth === 1);
	const title = h1?.text ?? file.replace(/\.md$/, '');
	return { slug: slugOf(file), file, title, html, headings, hasMermaid, description: describe(text, title) };
}

const cache = new Map<string, Doc>();

export function getDoc(slug: string): Doc | undefined {
	const file = bySlug.get(slug);
	if (!file) return undefined;
	let doc = cache.get(file);
	if (!doc) {
		doc = render(file, sources.get(file)!);
		cache.set(file, doc);
	}
	return doc;
}

export function allSlugs(): string[] {
	return [...bySlug.keys()].sort();
}

export interface NavEntry {
	slug: string;
	title: string;
}

export interface NavGroup {
	name: string;
	entries: NavEntry[];
}

/** Sidebar: top-level docs, then one group per subdirectory. */
export function nav(): NavGroup[] {
	const groups = new Map<string, NavEntry[]>();
	for (const slug of allSlugs()) {
		if (!slug) continue;
		const group = slug.includes('/') ? slug.slice(0, slug.indexOf('/')) : '';
		const key = bySlug.get(slug)!.endsWith('README.md') && !slug.includes('/') ? slug : group;
		const title = getDoc(slug)!.title;
		if (!groups.has(key)) groups.set(key, []);
		groups.get(key)!.push({ slug, title });
	}
	const names: Record<string, string> = {
		'': 'Guides',
		adr: 'Decision records',
		benchmarks: 'Benchmarks'
	};
	return [...groups.entries()]
		.sort(([a], [b]) => (a === '' ? -1 : b === '' ? 1 : a.localeCompare(b)))
		.map(([key, entries]) => ({
			name: names[key] ?? key,
			// A directory's README leads its group.
			entries: entries.sort((x, y) =>
				x.slug === key ? -1 : y.slug === key ? 1 : x.title.localeCompare(y.title)
			)
		}));
}

export interface SearchSection {
	/** Unique: route + anchor. */
	id: string;
	href: string;
	/** The doc's title. */
	doc: string;
	/** The section's heading ('' for text before the first heading). */
	heading: string;
	text: string;
}

/** Markdown → searchable plain text: markup, link targets and table rules go. */
function plainText(md: string): string {
	return decode(
		md
			.replace(/^```.*$/gm, ' ')
			.replace(/^\s*(?:[-+*]|\d+\.)\s+/gm, ' ')
			.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
			.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
			.replace(/<[^>]+>/g, ' ')
			.replace(/^\s*\|?[\s:|-]+\|[\s:|-]*$/gm, ' ')
			// Underscores stay: identifiers (RLX_*, snake_case) are what people search.
			.replace(/`/g, '')
			.replace(/[|*>#]/g, ' ')
	)
		.replace(/\s+/g, ' ')
		.trim();
}

/**
 * Every doc split at its headings, for the site search (/search.json). Anchors
 * are slugged as `render` slugs them, so a result lands on its heading.
 */
export function searchSections(): SearchSection[] {
	const out: SearchSection[] = [];
	const inline = new Marked();
	for (const slug of allSlugs()) {
		const doc = getDoc(slug)!;
		const slugger = new GithubSlugger();
		let heading = '';
		let id = '';
		let buf: string[] = [];
		const flush = () => {
			const text = plainText(buf.join('\n'));
			if (text || heading) {
				const href = docHref(slug) + (id ? `#${id}` : '');
				out.push({ id: href, href, doc: doc.title, heading, text });
			}
			buf = [];
		};
		for (const token of inline.lexer(sources.get(doc.file)!)) {
			if (token.type === 'heading') {
				flush();
				heading = decode(
					(inline.parseInline(token.text, { async: false }) as string).replace(/<[^>]+>/g, '')
				);
				id = slugger.slug(heading);
				// The page title is the doc itself, not a section of it.
				if (token.depth === 1) heading = id = '';
			} else buf.push(token.raw);
		}
		flush();
	}
	return out;
}
