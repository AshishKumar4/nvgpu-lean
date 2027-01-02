// The cards without WebGL2: each scene drawn flat and still on the card's own canvas.

import { fitCanvas, random } from '../hero/gl';
import type { Theme } from '../hero/hero';
import type { Stage } from './cards';
import { WIDTH } from './look';

const INKS: Record<Theme, { ground: string; plate: string; cell: string; lane: string; bank: string; read: string }> = {
	dark: { ground: '#081410', plate: '#12251e', cell: '#21392f', lane: '#34d399', bank: '#22b8c4', read: '#f0a53c' },
	light: { ground: '#e9f4ee', plate: '#d5e6dd', cell: '#bdd5c9', lane: '#059669', bank: '#0e8ba0', read: '#d97b0c' },
};

/** Draws in a scene's units, y up. */
class Pen {
	constructor(readonly ctx: CanvasRenderingContext2D, readonly ink: (typeof INKS)[Theme]) {}
	box(x: number, y: number, width: number, height: number, color: string, alpha = 1): void {
		this.ctx.globalAlpha = alpha;
		this.ctx.fillStyle = color;
		this.ctx.beginPath();
		this.ctx.roundRect(x - width, y - height, 2 * width, 2 * height, Math.min(2, width, height));
		this.ctx.fill();
	}
	line(points: number[][], color: string, width = 1, alpha = 1): void {
		const { ctx } = this;
		ctx.globalAlpha = alpha;
		ctx.strokeStyle = color;
		ctx.lineWidth = width;
		ctx.beginPath();
		points.forEach(([x, y]) => ctx.lineTo(x, y));
		ctx.stroke();
	}
}

const SKETCHES: Record<string, (pen: Pen) => void> = {
	simulate(pen) {
		const rand = random(4);
		pen.box(-180, 0, 200, 68, pen.ink.plate);
		for (let cycle = 0; cycle < 24; cycle++) {
			for (let row = 0; row < 10; row++) {
				const issues = row % 5 === (cycle + Math.floor(row / 5) * 2) % 5;
				pen.box(12 - 13 * cycle, 58.5 - 13 * row, 5.1, 4.9, issues ? pen.ink.lane : pen.ink.cell, issues ? 1 - 0.025 * cycle : 1);
			}
		}
		for (const [x, columns, rows, width, height] of [[58, 2, 16, 12, 8.2], [102, 3, 9, 17, 14.4], [176, 9, 18, 11, 7.3]]) {
			for (let i = 0; i < columns * rows; i++) {
				const busy = rand();
				pen.box(x + width * (i % columns), 62 - height * Math.floor(i / columns), width / 2 - 1.1, height / 2 - 1, busy > 0.9 ? pen.ink.bank : busy > 0.84 ? pen.ink.read : pen.ink.cell);
			}
		}
	},
	lift(pen) {
		pen.box(-190, 0, 62, 66, pen.ink.plate);
		for (let i = 0; i < 8; i++) {
			const y = 54 - 15.5 * i;
			const [x, to] = [60 + 130 * (Math.floor(i / 2) % 2), 51 - 70 * Math.floor(i / 4) - 25 * (i % 2)];
			pen.line([[-134, y], [-40, y * 0.5 + to * 0.5], [x - 54, to]], pen.ink.bank, 1, 0.6);
			pen.box(-190, y, 54, 5.7, pen.ink.lane);
		}
		for (let j = 0; j < 4; j++) {
			const [x, y] = [60 + 130 * (j % 2), 38 - 70 * Math.floor(j / 2)];
			pen.box(x, y, 60, 31, pen.ink.plate);
			for (const k of [13, -12]) pen.box(x, y + k, 54, 5.7, pen.ink.lane, 0.85);
		}
	},
	mesh(pen) {
		const x = (i: number) => -216 + 144 * (i < 4 ? i : 7 - i);
		const y = (i: number) => (i < 4 ? 38 : -38);
		pen.line([[x(0), 38], [x(3), 38], [x(4), -38], [x(7), -38], [x(0), 38]], pen.ink.bank, 3, 0.6);
		for (let i = 0; i < 8; i++) {
			pen.box(x(i), y(i), 54, 31, pen.ink.plate);
			for (let k = 0; k < 8; k++) pen.box(x(i) + (k < 4 ? -14 : 14), y(i) - 19.5 + 13 * (k % 4), 11.5, 5.4, (i - k + 8) % 8 < 5 ? pen.ink.lane : pen.ink.cell);
			for (let k = 0; k < 8; k++) pen.box(x(i) + (k < 4 ? -42 : 42), y(i) - 19.5 + 13 * (k % 4), 8, 5, pen.ink.cell);
			const next = (i + 1) % 8;
			pen.box((x(i) + x(next)) / 2, (y(i) + y(next)) / 2, 6, 4, pen.ink.read);
		}
	},
	prove(pen) {
		const { ctx, ink } = pen;
		for (let k = 0; k < 8; k++) {
			ctx.globalAlpha = 1;
			ctx.strokeStyle = k < 4 ? ink.lane : k < 5 ? ink.bank : ink.cell;
			ctx.lineWidth = 20;
			ctx.beginPath();
			ctx.arc(-190, 0, 48, (k * Math.PI) / 4 + 0.04, ((k + 1) * Math.PI) / 4 - 0.04);
			ctx.stroke();
		}
		pen.box(-190, 0, 9, 9, ink.lane);
		for (const y of [48, 0, -48]) pen.line([[-90, y], [WIDTH, y]], ink.cell, 1.5);
		for (let x = -60; x < 420; x += 50) {
			pen.line([[x, 48], [x + 25, 0], [x + 50, -48]], ink.lane, 1.8, 0.9);
			pen.line([[x + 50, -48], [x + 150, 48]], ink.bank, 1.2, 0.5);
			pen.box(x, 48, 5, 5, ink.lane);
			pen.box(x + 25, 0, 2.5, 9, ink.read);
			pen.box(x + 50, -48, 5, 5, ink.bank);
		}
	},
};

export function openSketches(start: Theme): Stage {
	const redraws: (() => void)[] = [];
	let theme = start;
	return {
		add(canvas) {
			const ctx = canvas.getContext('2d', { alpha: false })!;
			const draw = () => {
				fitCanvas(canvas, 2);
				const { width, height } = canvas;
				const ink = INKS[theme];
				ctx.resetTransform();
				ctx.globalAlpha = 1;
				ctx.fillStyle = ink.ground;
				ctx.fillRect(0, 0, width, height);
				const scale = (width / canvas.clientWidth) * Math.min(1, canvas.clientWidth / WIDTH);
				ctx.setTransform(scale, 0, 0, -scale, width / 2, height / 2);
				SKETCHES[canvas.dataset.scene!](new Pen(ctx, ink));
			};
			redraws.push(draw);
			new ResizeObserver(draw).observe(canvas);
		},
		setTheme(next) {
			theme = next;
			for (const redraw of redraws) redraw();
		},
	};
}
