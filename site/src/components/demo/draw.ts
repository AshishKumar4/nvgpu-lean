// Canvases: the picture, its wrong pixels, matrices as heatmaps, and one SM's issue timeline.

export function bytesOf(hex: string): Uint8Array<ArrayBuffer> {
	const out = new Uint8Array(hex.length / 2);
	for (let i = 0; i < out.length; i += 1) out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
	return out;
}

export function paint(canvas: HTMLCanvasElement, rgba: Uint8Array, size: number): void {
	canvas.width = size;
	canvas.height = size;
	const image = new ImageData(size, size);
	image.data.set(rgba);
	canvas.getContext('2d')!.putImageData(image, 0, 0);
}

export function wrongPixels(got: Uint8Array, expected: Uint8Array): number[] {
	const wrong: number[] = [];
	for (let i = 0; i < got.length; i += 4) {
		if (got[i] !== expected[i] || got[i + 1] !== expected[i + 1] || got[i + 2] !== expected[i + 2] || got[i + 3] !== expected[i + 3]) wrong.push(i / 4);
	}
	return wrong;
}

/** The expected picture faded, with each wrong pixel lit. */
export function paintWrong(canvas: HTMLCanvasElement, expected: Uint8Array, wrong: number[], size: number): void {
	const light = document.documentElement.dataset.theme === 'light';
	const faded = new Uint8Array(expected.length);
	for (let i = 0; i < expected.length; i += 4) {
		const gray = 0.3 * expected[i]! + 0.55 * expected[i + 1]! + 0.15 * expected[i + 2]!;
		const level = light ? 226 + gray * 0.08 : 14 + gray * 0.16;
		faded.set([level, level + 3, level + 1, 255], i);
	}
	for (const pixel of wrong) faded.set([255, 74, 74, 255], 4 * pixel);
	paint(canvas, faded, size);
}

const color = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** `values`, row by row, from the theme's negative color through its zero to its positive one. */
export function heat(canvas: HTMLCanvasElement, values: ArrayLike<number>, rows: number, cols: number, scale: number): void {
	canvas.width = cols;
	canvas.height = rows;
	const context = canvas.getContext('2d')!;
	// The colors as the browser reads them, whatever they are written as.
	const rgb = ['--demo-negative', '--demo-zero', '--demo-positive'].map((name) => {
		context.fillStyle = color(name);
		context.fillRect(0, 0, 1, 1);
		return context.getImageData(0, 0, 1, 1).data;
	});
	const image = context.createImageData(cols, rows);
	for (let i = 0; i < rows * cols; i += 1) {
		const value = values[i]!;
		const t = Number.isFinite(value) ? Math.min(Math.abs(value) / scale, 1) ** 0.75 : 1;
		const end = rgb[value < 0 ? 0 : 2]!;
		for (let c = 0; c < 3; c += 1) image.data[4 * i + c] = rgb[1]![c]! + (end[c]! - rgb[1]![c]!) * t;
		image.data[4 * i + 3] = 255;
	}
	context.putImageData(image, 0, 0);
}

export const classes = ['compute', 'memory', 'sync', 'tensor'] as const;
export type Class = (typeof classes)[number];

export interface Issue {
	cycle: number;
	warp: number;
	text: string;
	class: Class;
}

export interface Operation {
	name: string;
	from: number;
	to: number;
}

export interface Trace {
	warps: number;
	issues: Issue[];
	operations: Operation[];
}

const names: Record<string, string> = {
	mmaT: 'tensor core multiply', mmaT2: 'two-core multiply', mma: 'tensor core multiply', tensor: 'tensor copy', commit: 'commit',
};

function classOf(opcode: string): Class {
	if (/^UTC\w*MMA$/.test(opcode) || opcode.startsWith('TTU')) return 'tensor';
	if (/^(BAR|SYNCS|UTCBAR|MEMBAR|FENCE|BSYNC|WARPSYNC|UTCFENCE)/.test(opcode)) return 'sync';
	if (/^(LD|ST|ATOM|RED|UBLKCP|UTMA|TLD|TTMEM|UTCST|UTCLD)/.test(opcode)) return 'memory';
	return 'compute';
}

/** One SM's lines of the simulator's trace (`Launch.trace`, `Launch.traceSm`): the first thread block's issues, and the
 * asynchronous operations started for it. */
export function traceOf(lines: string[]): Trace {
	const issues: Issue[] = [];
	const operations = new Map<string, Operation>();
	let block: string | undefined;
	for (const line of lines) {
		const issue = /^issue cycle (\d+) SM \d+ CTA (\d+) warp (\d+) pc \d+ (\w+)\[(.*?)\] after /.exec(line);
		if (issue) {
			const [, cycle, cta, warp, opcode, modifiers] = issue as unknown as [string, string, string, string, string, string];
			block ??= cta;
			if (cta !== block) continue;
			const text = [opcode, ...modifiers.split(', ').filter(Boolean)].join('.');
			issues.push({ cycle: Number(cycle), warp: Number(warp), text, class: classOf(opcode) });
			continue;
		}
		const started = /^async (\d+) new (\d+) (\w+) /.exec(line);
		if (started) operations.set(started[2]!, { name: names[started[3]!] ?? 'copy', from: Number(started[1]), to: Number(started[1]) });
		const ended = /^async (\d+) done (\d+)$/.exec(line);
		if (ended) {
			const operation = operations.get(ended[2]!);
			if (operation) operation.to = Number(ended[1]);
		}
	}
	return {
		warps: issues.reduce((most, { warp }) => Math.max(most, warp + 1), 0),
		issues,
		operations: [...operations.values()].filter(({ name }) => name !== 'commit'),
	};
}

const ROW = 18;
const LABEL = 62;

/** Each warp a row, each instruction a tick where it issued; the wait at a barrier shaded from a warp's arrival to its
 * next instruction; asynchronous operations as bars below; `race` marked. */
export function timeline(canvas: HTMLCanvasElement, trace: Trace, cycles: number, race?: number): (x: number, y: number) => string | undefined {
	const width = canvas.clientWidth;
	const rows = trace.warps + trace.operations.length;
	const height = rows * ROW + 22;
	const dpr = devicePixelRatio || 1;
	canvas.width = width * dpr;
	canvas.height = height * dpr;
	canvas.style.height = `${height}px`;
	const context = canvas.getContext('2d')!;
	context.scale(dpr, dpr);
	const x = (cycle: number) => LABEL + (cycle / cycles) * (width - LABEL - 8);
	const colors = Object.fromEntries(classes.map((name) => [name, color(`--demo-${name}`)])) as Record<Class, string>;
	context.font = `500 11px ${color('--nvgpu-font') || 'sans-serif'}`;
	context.textBaseline = 'middle';

	const byWarp = Array.from({ length: trace.warps }, (_, warp) => trace.issues.filter((issue) => issue.warp === warp));
	byWarp.forEach((issues, row) => {
		const top = row * ROW;
		context.fillStyle = color('--sl-color-gray-3');
		context.fillText(`Warp ${row}`, 0, top + ROW / 2);
		context.fillStyle = color('--nvgpu-rule');
		const last = issues.at(-1)?.cycle ?? 0;
		context.fillRect(x(issues[0]?.cycle ?? 0), top + ROW / 2 - 0.5, x(last) - x(issues[0]?.cycle ?? 0), 1);
		issues.forEach((issue, i) => {
			if (issue.text.startsWith('BAR.') && issues[i + 1]) {
				context.globalAlpha = 0.34;
				context.fillStyle = colors.sync;
				context.fillRect(x(issue.cycle), top + 4, Math.max(x(issues[i + 1]!.cycle) - x(issue.cycle), 1), ROW - 8);
				context.globalAlpha = 1;
			}
		});
		for (const issue of issues) {
			context.fillStyle = colors[issue.class];
			context.fillRect(x(issue.cycle), top + 3, issue.class === 'compute' ? 1 : 2, ROW - 6);
		}
	});
	// Before the first instruction, the launch on its way to the cores.
	const first = trace.issues.reduce((least, { cycle }) => Math.min(least, cycle), cycles);
	const launching = ['The launch reaching the cores', 'Launch'].find((text) => context.measureText(text).width + 18 < x(first) - LABEL);
	if (launching) {
		context.fillStyle = color('--nvgpu-rule');
		context.fillRect(LABEL, 3, x(first) - LABEL - 6, trace.warps * ROW - 6);
		context.fillStyle = color('--sl-color-gray-2');
		context.textAlign = 'center';
		context.fillText(launching, (LABEL + x(first) - 6) / 2, (trace.warps * ROW) / 2);
		context.textAlign = 'left';
	}
	trace.operations.forEach(({ name, from, to }, i) => {
		const top = (trace.warps + i) * ROW;
		context.fillStyle = color('--sl-color-gray-3');
		context.fillText('Hardware', 0, top + ROW / 2);
		context.fillStyle = name.includes('multiply') ? colors.tensor : colors.memory;
		context.beginPath();
		context.roundRect(x(from), top + 3, Math.max(x(to) - x(from), 3), ROW - 6, 3);
		context.fill();
		const label = `${name}, ${to - from} cycles`;
		const room = context.measureText(label).width + 10;
		const left = x(to) + room < width;
		context.fillStyle = color('--sl-color-gray-2');
		context.textAlign = left ? 'left' : 'right';
		context.fillText(label, left ? x(to) + 6 : x(from) - 6, top + ROW / 2);
		context.textAlign = 'left';
	});
	if (race !== undefined) {
		context.fillStyle = color('--demo-wrong');
		context.fillRect(x(race), 0, 1.5, rows * ROW);
	}
	context.fillStyle = color('--sl-color-gray-3');
	context.fillText('0', LABEL, height - 8);
	context.textAlign = 'right';
	context.fillText(`${cycles.toLocaleString('en-US')} cycles`, width - 4, height - 8);
	context.textAlign = 'left';

	return (px, py) => {
		const row = Math.floor(py / ROW);
		const issues = byWarp[row];
		if (!issues || issues.length === 0) return undefined;
		const near = issues.reduce((best, issue) => (Math.abs(x(issue.cycle) - px) < Math.abs(x(best.cycle) - px) ? issue : best));
		if (Math.abs(x(near.cycle) - px) > 12) return undefined;
		return `Warp ${row}, cycle ${near.cycle.toLocaleString('en-US')}: ${near.text}`;
	};
}
