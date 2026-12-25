import { docHref, nav } from '#lib/server/docs.ts';
import type { LayoutServerLoad } from './$types';

export const load: LayoutServerLoad = () => ({
	nav: nav().map((group) => ({
		name: group.name,
		entries: group.entries.map((e) => ({ ...e, href: docHref(e.slug) }))
	})),
	home: docHref('')
});
