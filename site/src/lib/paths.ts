import { resolve } from '$app/paths';

/** The base path ('' or e.g. '/rlx'), for stripping it off a pathname. */
export const base = resolve('/').replace(/\/$/, '');
