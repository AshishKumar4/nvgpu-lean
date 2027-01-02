// The landing page's hero: a launch on a B200 whose active mask spells "nvgpu",
// started after the page has painted. Without a GPU to draw it the hero shows its
// still frame instead (src/styles/landing.css); with reduced motion the shader
// draws the running chip once.

export type Theme = 'dark' | 'light';

/** A running drawing, which follows the page's color theme. */
export interface Field {
	setTheme(theme: Theme): void;
}

export const theme = (): Theme => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

/** Keep `field` in the page's theme as a reader switches it. */
export function followTheme(field: Field): void {
	new MutationObserver(() => field.setTheme(theme())).observe(document.documentElement, { attributeFilter: ['data-theme'] });
}

/** Resolves once the browser has painted again. */
export function nextPaint(): Promise<void> {
	return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

export async function startHero(hero: HTMLElement): Promise<void> {
	await nextPaint();
	const canvas = hero.querySelector<HTMLCanvasElement>('canvas')!;
	const gpcSMs = hero.dataset.gpcSms!.split(',').map(Number);
	const family = getComputedStyle(document.documentElement).getPropertyValue('--nvgpu-font-display').trim() || 'sans-serif';
	// Load the first family only: a fallback face such as local("Arial") may be missing and fail the whole load.
	const face = family.split(',')[0];
	try {
		const [{ startDie }] = await Promise.all([
			import('./die'),
			document.fonts.load(`650 100px ${face}`, 'nvgpu').catch(() => undefined),
		]);
		const field = startDie(hero, canvas, 'nvgpu', family, theme(), gpcSMs);
		if (field) {
			hero.dataset.mode = 'live';
			followTheme(field);
			return;
		}
	} catch (error) {
		console.error(error);
	}
	hero.dataset.mode = 'still';
}
