# RLX project site

The site at <https://mit-rlx.github.io/rlx/>: a landing page, the docs, search,
and the browser demos. SvelteKit with `adapter-static`; every page is
prerendered and deployed to GitHub Pages by
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) on each push
to `main` that touches `site/`, `docs/` or `crates/`.

## Develop

```sh
just site-dev          # http://localhost:5173, live reload of site/ and docs/*.md
```

Node ≥ 22.17. The dev server also serves the browser demos at `/demos/app/`
from `crates/bindings/rlx-web/web/` (build their wasm with `just build-web`),
and the Qwen3.5 chat at `/demos/app/qwen/` from a sibling `../rlx-models`
checkout (`just web-models-build` there; another location via
`RLX_MODELS_WEB`).

## Build

```sh
just site-build base=/rlx   # the site alone, into site/build
just build-pages            # site + wasm demos, into _site (what CI deploys)
python3 -m http.server -d _site
```

`base` is the path the site is served under (`/rlx` for the project page;
empty for a root). CI takes it, and the absolute URL used for canonical links,
Open Graph and the sitemap (`SITE_URL`), from `actions/configure-pages`.

## Where things come from

| On the site | Source |
|-------------|--------|
| Docs pages, sidebar, search index (`/search.json`) | `docs/**/*.md`, read at build time by `src/lib/server/docs.ts`; nothing is copied |
| Version on the landing page | `[workspace.package] version` in `Cargo.toml` |
| Citation formats, `rlx.bib`, `rlx.ris` | `src/lib/citation.ts` (the preferred citation in `CITATION.cff`) |
| Demos at `/demos/app/` | `crates/bindings/rlx-web/web/` and rlx-models' `rlx-models-web/web/`, copied by `crates/bindings/rlx-web/tools/build_site.py` |
| Icons | Lucide (`@lucide/svelte`, ISC); the RLX mark is `static/favicon.svg` |

Links in a doc are written as GitHub resolves them. Links between docs become
site pages; links elsewhere in the repo go to GitHub. The build fails on any
internal link or `#anchor` that does not resolve.

## Deploying

One-time: **Settings → Pages → Source: GitHub Actions**. After that every
qualifying push to `main` deploys, or run the **Pages** workflow by hand
(**Actions → Pages → Run workflow**).
