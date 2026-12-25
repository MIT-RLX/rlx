// The paper's citation in every format the site offers, from one record (the
// preferred-citation of CITATION.cff). Styled formats carry <em> for the
// container title; `text` is the same without markup.

export const paper = {
	title: 'RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust',
	// APA asks for sentence case; proper nouns kept.
	titleSentence: 'RLX: A unified multi-backend tensor compiler and distributed runtime in Rust',
	authors: [
		{ given: 'Eugene', family: 'Hauptmann' },
		{ given: 'Nataliya', family: 'Kosmyna' }
	],
	booktitle: '2026 IEEE High Performance Extreme Computing Conference (HPEC)',
	publisher: 'IEEE',
	year: 2026,
	month: 9,
	pages: [1, 6],
	doi: '10.1109/HPEC72120.2026.11802156',
	url: 'https://ieeexplore.ieee.org/document/11802156',
	arxiv: '2609.37916'
};

export interface Citation {
	id: string;
	label: string;
	/** Markup for display (and rich-text copy); plain formats are escaped text. */
	html: string;
	text: string;
	/** Monospace source formats (BibTeX, RIS, JSON) vs prose styles. */
	code: boolean;
}

const [a, b] = paper.authors;
const doiUrl = `https://doi.org/${paper.doi}`;
const pages = `${paper.pages[0]}–${paper.pages[1]}`;
const em = (s: string) => `<em>${s}</em>`;
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const strip = (s: string) =>
	s
		.replace(/<[^>]+>/g, '')
		.replace(/&lt;/g, '<')
		.replace(/&gt;/g, '>')
		.replace(/&amp;/g, '&');

const bibtex = `@inproceedings{rlx2026,
  title     = {${paper.title}},
  author    = {${a.family}, ${a.given} and ${b.family}, ${b.given}},
  booktitle = {${paper.booktitle}},
  publisher = {${paper.publisher}},
  year      = {${paper.year}},
  pages     = {${paper.pages[0]}--${paper.pages[1]}},
  doi       = {${paper.doi}},
  url       = {${paper.url}}
}`;

const bibtexArxiv = `@misc{rlx2026arxiv,
  title         = {${paper.title}},
  author        = {${a.family}, ${a.given} and ${b.family}, ${b.given}},
  year          = {${paper.year}},
  eprint        = {${paper.arxiv}},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/${paper.arxiv}}
}`;

const ris = [
	'TY  - CONF',
	`AU  - ${a.family}, ${a.given}`,
	`AU  - ${b.family}, ${b.given}`,
	`TI  - ${paper.title}`,
	`T2  - ${paper.booktitle}`,
	`PY  - ${paper.year}`,
	`SP  - ${paper.pages[0]}`,
	`EP  - ${paper.pages[1]}`,
	`PB  - ${paper.publisher}`,
	`DO  - ${paper.doi}`,
	`UR  - ${paper.url}`,
	'ER  - '
].join('\n');

const cslJson = JSON.stringify(
	[
		{
			id: 'rlx2026',
			type: 'paper-conference',
			title: paper.title,
			author: paper.authors,
			'container-title': paper.booktitle,
			publisher: paper.publisher,
			issued: { 'date-parts': [[paper.year, paper.month]] },
			page: `${paper.pages[0]}-${paper.pages[1]}`,
			DOI: paper.doi,
			URL: paper.url
		}
	],
	null,
	2
);

const styled: [string, string, string][] = [
	[
		'apa',
		'APA',
		`${a.family}, ${a.given[0]}., &amp; ${b.family}, ${b.given[0]}. (${paper.year}). ${paper.titleSentence}. In ${em(paper.booktitle)} (pp. ${pages}). ${paper.publisher}. ${doiUrl}`
	],
	[
		'mla',
		'MLA',
		`${a.family}, ${a.given}, and ${b.given} ${b.family}. “${paper.title}.” ${em(paper.booktitle)}, ${paper.publisher}, ${paper.year}, pp. ${pages}, ${doiUrl}.`
	],
	[
		'chicago',
		'Chicago',
		`${a.family}, ${a.given}, and ${b.given} ${b.family}. ${paper.year}. “${paper.title}.” In ${em(paper.booktitle)}, ${pages}. ${paper.publisher}. ${doiUrl}.`
	],
	[
		'ieee',
		'IEEE',
		`${a.given[0]}. ${a.family} and ${b.given[0]}. ${b.family}, “${paper.title},” in ${em(`Proc. ${paper.booktitle}`)}, ${paper.year}, pp. ${pages}, doi: ${paper.doi}.`
	],
	[
		'harvard',
		'Harvard',
		`${a.family}, ${a.given[0]}. and ${b.family}, ${b.given[0]}. (${paper.year}) ‘${paper.title}’, in ${em(paper.booktitle)}. ${paper.publisher}, pp. ${pages}. doi: ${paper.doi}.`
	]
];

const source: [string, string, string][] = [
	['bibtex', 'BibTeX', bibtex],
	['bibtex-arxiv', 'BibTeX (arXiv)', bibtexArxiv]
];
const files: [string, string, string][] = [
	['ris', 'RIS', ris],
	['csl', 'CSL-JSON', cslJson]
];

export const citations: Citation[] = [
	...source.map(([id, label, text]) => ({ id, label, text, html: esc(text), code: true })),
	...styled.map(([id, label, html]) => ({ id, label, html, text: strip(html), code: false })),
	...files.map(([id, label, text]) => ({ id, label, text, html: esc(text), code: true }))
];

/** Download files: `/rlx.bib` (both entries) and `/rlx.ris`. */
export const bibFile = `${bibtex}\n\n${bibtexArxiv}\n`;
export const risFile = `${ris}\n`;
