import { bibFile } from '#lib/citation.ts';

// Prerendered to a file at /rlx.bib (no trailing slash: it is a file, not a page).
export const prerender = true;
export const trailingSlash = 'never';

export const GET = () =>
	new Response(bibFile, { headers: { 'content-type': 'application/x-bibtex; charset=utf-8' } });
