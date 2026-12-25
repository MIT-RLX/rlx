import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

// GitHub Pages serves a project site under /<repo>; CI passes the base path
// from actions/configure-pages. Empty for local dev and `vite preview`.
const base = (process.env.BASE_PATH ?? '') as '' | `/${string}`;
// The deployed site's absolute URL (canonical links, Open Graph, sitemap); CI
// passes actions/configure-pages' base_url.
const siteUrl = (process.env.SITE_URL ?? 'https://mit-rlx.github.io/rlx').replace(/\/$/, '');

// Browser demos, mounted under demos/app/ as `just build-pages` deploys them:
// the rlx-web pages (wasm via `just build-web`), and the Qwen3.5 chat from a
// sibling rlx-models checkout (wasm via its `just web-models-build`; override
// the location with RLX_MODELS_WEB). In dev they are served from source.
const MOUNTS = [
	{
		at: 'qwen/',
		dir: process.env.RLX_MODELS_WEB ?? join(import.meta.dirname, '../../rlx-models/crates/rlx-models-web/web'),
		build: '<code>just web-models-build</code> in rlx-models'
	},
	{
		at: '',
		dir: join(import.meta.dirname, '../crates/bindings/rlx-web/web'),
		build: '<code>just build-web</code>'
	}
];
const MIME: Record<string, string> = {
	'.html': 'text/html; charset=utf-8',
	'.js': 'text/javascript',
	'.mjs': 'text/javascript',
	'.css': 'text/css',
	'.json': 'application/json',
	'.wasm': 'application/wasm',
	'.svg': 'image/svg+xml',
	'.png': 'image/png'
};

function devDemos(): Plugin {
	const prefix = `${base}/demos/app/`;
	return {
		name: 'rlx-dev-demos',
		apply: 'serve',
		configureServer(server) {
			server.middlewares.use((req, res, next) => {
				const url = (req.url ?? '').split('?')[0];
				if (url === `${base}/demos/app` || url === `${prefix}qwen`) {
					res.writeHead(301, { location: `${url}/` }).end();
					return;
				}
				if (!url.startsWith(prefix)) return next();
				const rest = decodeURIComponent(url.slice(prefix.length));
				const mount = MOUNTS.find((m) => rest.startsWith(m.at))!;
				if (!existsSync(join(mount.dir, 'pkg'))) {
					res.writeHead(503, { 'content-type': MIME['.html'] });
					res.end(`<p>This demo's wasm is not built (${mount.dir}). Run ${mount.build}.</p>`);
					return;
				}
				let file = normalize(join(mount.dir, rest.slice(mount.at.length)));
				if (!file.startsWith(normalize(mount.dir))) return next();
				if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html');
				if (!existsSync(file)) return next();
				res.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream' });
				res.end(readFileSync(file));
			});
		}
	};
}

export default defineConfig({
	plugins: [
		devDemos(),
		sveltekit({
			compilerOptions: {
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			// 404.html: GitHub Pages serves it for any unknown URL; it boots the app,
			// which renders +error.svelte for the path.
			adapter: adapter({ pages: 'build', assets: 'build', fallback: '404.html', strict: true }),
			paths: { base, relative: false },
			prerender: {
				// The wasm demos are copied in next to the site after the build
				// (`just build-pages`), so links into /demos/app/ do not resolve here.
				handleHttpError: ({ path, message }) => {
					if (path.startsWith(`${base}/demos/app/`)) return;
					throw new Error(message);
				}
			}
		})
	],
	define: { __SITE_URL__: JSON.stringify(siteUrl) },
	// Docs are read from the repo's docs/ directory, outside this package.
	server: { fs: { allow: ['..'] } }
});
