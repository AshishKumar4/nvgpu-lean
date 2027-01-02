// The colors of the silicon in each theme, for the hero and the cards below it.

import type { Finish } from './gl';
import type { Theme } from './hero';

export type Color = [number, number, number];

export interface Palette {
	/** The dark past the chip, the package, the plates blocks sit on, the logic and the memories. */
	base: Color;
	substrate: Color;
	plate: Color;
	metal: Color;
	sram: Color;
	/** Light: a running lane, a warp's issue, a bank of shared memory, a read. */
	lane: Color;
	hot: Color;
	bank: Color;
	read: Color;
	/** Ambient light, diffuse light, sheen, and how strongly fine lines split it into color. */
	shine: [number, number, number, number];
	/** 0 where lit cells add light to the chip, 1 where they are painted over a bright one. */
	over: 0 | 1;
	finish: Finish;
}

export const PALETTES: Record<Theme, Palette> = {
	dark: {
		base: [0.02, 0.045, 0.036],
		substrate: [0.013, 0.034, 0.027],
		plate: [0.034, 0.072, 0.062],
		metal: [0.088, 0.16, 0.14],
		sram: [0.075, 0.12, 0.15],
		lane: [0.07, 0.95, 0.58],
		hot: [0.6, 0.8, 0.6],
		bank: [0.05, 0.68, 0.72],
		read: [1.7, 0.86, 0.22],
		shine: [0.6, 0.85, 0.26, 0.2],
		over: 0,
		finish: { threshold: 0.45, glow: [0.6, 0.75], vignette: 0.45, knee: 0.8 },
	},
	light: {
		base: [0.98, 0.99, 0.983],
		substrate: [0.925, 0.965, 0.945],
		plate: [0.875, 0.93, 0.905],
		metal: [0.77, 0.86, 0.82],
		sram: [0.76, 0.84, 0.89],
		lane: [0.02, 0.58, 0.39],
		hot: [0, 0, 0],
		bank: [0.06, 0.52, 0.62],
		read: [0.93, 0.5, 0.08],
		shine: [0.86, 0.2, 0.05, 0.17],
		over: 1,
		finish: { threshold: 1.2, glow: [0.1, 0.1], vignette: 0.06, knee: 1 },
	},
};
