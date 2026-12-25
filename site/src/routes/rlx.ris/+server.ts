import { risFile } from '#lib/citation.ts';

// Prerendered to a file at /rlx.ris (no trailing slash: it is a file, not a page).
export const prerender = true;
export const trailingSlash = 'never';

export const GET = () =>
	new Response(risFile, {
		headers: { 'content-type': 'application/x-research-info-systems; charset=utf-8' }
	});
