import { allSlugs, getDoc } from '#lib/server/docs.ts';
import { error } from '@sveltejs/kit';
import type { EntryGenerator, PageServerLoad } from './$types';

// One page per docs/**/*.md, including ones no other page links to.
export const entries: EntryGenerator = () => allSlugs().map((slug) => ({ slug }));

export const load: PageServerLoad = ({ params }) => {
	// With `trailingSlash = 'always'` the rest parameter keeps the slash.
	const slug = params.slug.replace(/\/$/, '');
	const doc = getDoc(slug);
	if (!doc) error(404, `No doc at docs/${slug}`);
	return {
		doc,
		source: `https://github.com/MIT-RLX/rlx/blob/main/docs/${doc.file}`
	};
};
