import { searchSections } from '#lib/server/docs.ts';

// The search index, prerendered to /search.json and fetched the first time
// the search dialog opens.
export const prerender = true;
export const trailingSlash = 'never';

export const GET = () =>
	new Response(JSON.stringify(searchSections()), {
		headers: { 'content-type': 'application/json' }
	});
