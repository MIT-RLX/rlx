// System / light / dark. `system` (the default) stores nothing and leaves
// data-theme unset, so CSS follows prefers-color-scheme; app.html applies a
// stored choice before first paint.

export type Theme = 'system' | 'light' | 'dark';

const KEY = 'rlx-theme';

function stored(): Theme {
	if (typeof localStorage === 'undefined') return 'system';
	const t = localStorage.getItem(KEY);
	return t === 'light' || t === 'dark' ? t : 'system';
}

class ThemeState {
	choice = $state<Theme>(stored());
	#systemDark = $state(
		typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches
	);

	constructor() {
		if (typeof matchMedia === 'undefined') return;
		matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
			this.#systemDark = e.matches;
		});
	}

	/** The side actually shown. */
	get resolved(): 'light' | 'dark' {
		if (this.choice !== 'system') return this.choice;
		return this.#systemDark ? 'dark' : 'light';
	}

	set(t: Theme) {
		this.choice = t;
		const root = document.documentElement;
		if (t === 'system') {
			delete root.dataset.theme;
			localStorage.removeItem(KEY);
		} else {
			root.dataset.theme = t;
			localStorage.setItem(KEY, t);
		}
	}
}

export const theme = new ThemeState();
