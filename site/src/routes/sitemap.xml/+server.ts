import { allSlugs } from '#lib/server/docs.ts';

// Every page, prerendered to /sitemap.xml with absolute URLs.
export const prerender = true;
export const trailingSlash = 'never';

export const GET = () => {
	const paths = ['/', '/demos/', ...allSlugs().map((s) => (s ? `/docs/${s}/` : '/docs/'))];
	const urls = paths.map((p) => `  <url><loc>${__SITE_URL__}${p}</loc></url>`).join('\n');
	return new Response(
		`<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`,
		{ headers: { 'content-type': 'application/xml' } }
	);
};
