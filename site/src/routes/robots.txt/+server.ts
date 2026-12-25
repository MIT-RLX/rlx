// Prerendered to /robots.txt; names the sitemap, which needs the site's URL.
export const prerender = true;
export const trailingSlash = 'never';

export const GET = () =>
	new Response(`User-agent: *\nDisallow:\n\nSitemap: ${__SITE_URL__}/sitemap.xml\n`, {
		headers: { 'content-type': 'text/plain' }
	});
