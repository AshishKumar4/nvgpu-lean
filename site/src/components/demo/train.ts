// The perceptron (examples/specs/mnist.cu) trained on the simulated GPU. Its first step is timed, cycle by cycle; the
// rest run functionally, the same instructions without their timing. The page keeps the loop and the drawings; every
// number of the network's is the kernels'.
import { choice, count, h, onceSeen, onTheme, part } from './dom';
import { bytesOf } from './draw';
import { claim, type Counters, onLoading, type Seat } from './engine';
import { type Gpu, gpuOf, gpus } from './presets';
import { breakdown, clocks } from './report';
import { command, seconds } from './shared';

const TRAIN = 1024;
const TEST = 256;
const ROWS = TRAIN + TEST + 128;
const rates: Record<number, number> = { 16: 0.1, 64: 0.3, 128: 0.5 };
const names = ['Forward, layer 1', 'Forward, layer 2 and loss', 'Backward', 'Update layer 2', 'Update layer 1'];
const FORWARD = [0, 1];
const STEP = [0, 1, 2, 3, 4];

interface Ran {
	launches: { name: string; counters: Counters }[];
	buffers: Record<string, string>;
	error?: undefined;
}
interface Opened {
	gpu: { key: string; name: string; sms: number; clockMHz: number; tf32PerCycle: number };
	error?: undefined;
}

const floatsOf = (hex: string) => new Float32Array(bytesOf(hex).buffer);

/** Multiplies and adds of a step: each layer forward and backward, and the second layer's gradient to the first. */
const flopsOf = (batch: number): number => 2 * batch * (2 * 256 * 64 + 3 * 64 * 10);

/** A drawing as MNIST's digits are made, then as mnist.py makes them 16 x 16: 20 x 20 about its centre of mass in 28 x
 * 28, the middle 24 x 24 averaged. */
function digit(pad: HTMLCanvasElement): Float32Array<ArrayBuffer> | undefined {
	const { width, height } = pad;
	const ink = pad.getContext('2d')!.getImageData(0, 0, width, height).data;
	let [left, top, right, bottom] = [width, height, -1, -1];
	for (let y = 0; y < height; y += 1) {
		for (let x = 0; x < width; x += 1) {
			if (ink[4 * (y * width + x) + 3]! < 32) continue;
			left = Math.min(left, x);
			right = Math.max(right, x);
			top = Math.min(top, y);
			bottom = Math.max(bottom, y);
		}
	}
	if (right < left) return undefined;
	const scale = 20 / Math.max(right - left + 1, bottom - top + 1);
	const small = document.createElement('canvas');
	small.width = 28;
	small.height = 28;
	const context = small.getContext('2d', { willReadFrequently: true })!;
	context.imageSmoothingQuality = 'high';
	const place = (dx: number, dy: number): Uint8ClampedArray => {
		context.clearRect(0, 0, 28, 28);
		context.drawImage(pad, left, top, right - left + 1, bottom - top + 1, dx, dy, (right - left + 1) * scale, (bottom - top + 1) * scale);
		return context.getImageData(0, 0, 28, 28).data;
	};
	let pixels = place(4, 4);
	let [mass, mx, my] = [0, 0, 0];
	for (let i = 0; i < 784; i += 1) {
		const value = pixels[4 * i + 3]!;
		mass += value;
		mx += value * (i % 28);
		my += value * Math.floor(i / 28);
	}
	pixels = place(Math.round(4 + 13.5 - mx / mass), Math.round(4 + 13.5 - my / mass));
	const out = new Float32Array(256);
	for (let r = 0; r < 16; r += 1) {
		for (let c = 0; c < 16; c += 1) {
			let total = 0;
			for (const [y, wy] of [[Math.floor(1.5 * r), 2 - (r % 2)], [Math.floor(1.5 * r) + 1, 1 + (r % 2)]] as const) {
				for (const [x, wx] of [[Math.floor(1.5 * c), 2 - (c % 2)], [Math.floor(1.5 * c) + 1, 1 + (c % 2)]] as const) {
					total += wy * wx * pixels[4 * (28 * (y + 2) + x + 2) + 3]!;
				}
			}
			out[r * 16 + c] = Math.round(total / 9) / 255;
		}
	}
	return out;
}

export function startTrain(root: HTMLElement): void {
	const $ = <E extends HTMLElement = HTMLElement>(name: string) => part<E>(root, name);
	const go = $<HTMLButtonElement>('go');
	const reset = $<HTMLButtonElement>('reset');
	const pad = $<HTMLCanvasElement>('pad');
	let gpu: Gpu = gpus[0];
	let batch = 64;
	let seat: Seat | undefined;
	let claimed: Promise<Seat> | undefined;
	let images: Promise<Uint8Array<ArrayBuffer>> | undefined;
	// What is running belongs to one opened spec; a change of GPU or batch opens another.
	let opened = 0;
	let training = false;
	let step = 0;
	const losses: number[] = [];
	const scores: [step: number, share: number][] = [];

	const folder = () => `kernels/${gpu.target}`;
	const now = (first: number): Uint8Array<ArrayBuffer> => {
		const view = new DataView(new ArrayBuffer(12));
		view.setInt32(0, batch, true);
		view.setInt32(4, first, true);
		view.setFloat32(8, rates[batch]!, true);
		return new Uint8Array(view.buffer);
	};

	/** Launches of the open spec on the batch from image `first`. */
	async function launch(launches: number[], first: number, functional: boolean, read: string[], drawn?: Float32Array<ArrayBuffer>, heard?: (line: string) => void): Promise<Ran> {
		const data: Record<string, Uint8Array<ArrayBuffer>> = { [`${folder()}/now.bin`]: now(first) };
		const writes = [{ buffer: 'now', file: 'now.bin' }] as { buffer: string; file: string; offset?: number }[];
		if (drawn) {
			data[`${folder()}/drawn.bin`] = new Uint8Array(drawn.buffer);
			writes.push({ buffer: 'x', file: 'drawn.bin', offset: first * 1024 });
		}
		const { answer } = await seat!.ask<Ran>({ run: 'step', writes, launches, functional, read }, [], data, heard);
		if (answer.error !== undefined) throw new Error(answer.error);
		return answer;
	}

	function curve(): void {
		const canvas = $<HTMLCanvasElement>('curve');
		const [width, height, dpr] = [canvas.clientWidth, 190, devicePixelRatio || 1];
		canvas.width = width * dpr;
		canvas.height = height * dpr;
		canvas.style.height = `${height}px`;
		const context = canvas.getContext('2d')!;
		context.scale(dpr, dpr);
		const style = getComputedStyle(document.documentElement);
		const color = (name: string) => style.getPropertyValue(name).trim();
		const steps = Math.max(40, losses.length);
		const x = (at: number) => 34 + (at / steps) * (width - 72);
		const y = (share: number) => 12 + (1 - share) * (height - 34);
		const highest = 2.5;
		context.font = `500 11px ${color('--nvgpu-font') || 'sans-serif'}`;
		context.textBaseline = 'middle';
		context.strokeStyle = color('--nvgpu-rule');
		for (const mark of [0, 0.5, 1]) {
			context.beginPath();
			context.moveTo(x(0), y(mark));
			context.lineTo(x(steps), y(mark));
			context.stroke();
			context.fillStyle = color('--demo-memory');
			context.textAlign = 'right';
			context.fillText(String(mark * highest), 28, y(mark));
			context.fillStyle = color('--sl-color-accent');
			context.textAlign = 'left';
			context.fillText(`${100 * mark}%`, width - 32, y(mark));
		}
		context.fillStyle = color('--sl-color-gray-3');
		context.textAlign = 'center';
		context.fillText(`${steps} steps`, x(steps) - 20, height - 6);
		const line = (points: [number, number][], name: string, thick: number) => {
			context.strokeStyle = color(name);
			context.lineWidth = thick;
			context.lineJoin = 'round';
			context.beginPath();
			for (const [at, share] of points) context.lineTo(x(at), y(Math.min(share, 1)));
			context.stroke();
		};
		line(losses.map((loss, i) => [i, loss / highest]), '--demo-memory', 1.75);
		line(scores, '--sl-color-accent', 2.5);
	}

	/** How many of the unseen digits the network has right. */
	async function examine(mine: number): Promise<void> {
		let hits = 0;
		for (let first = TRAIN; first < TRAIN + TEST; first += batch) {
			hits += floatsOf((await launch(FORWARD, first, true, ['score'])).buffers.score!)[1]!;
			if (mine !== opened) return;
		}
		scores.push([step, hits / TEST]);
		$('accuracy').textContent = `${Math.round((100 * hits) / TEST)}%`;
	}

	function learned(answer: Ran): void {
		const loss = floatsOf(answer.buffers.score!)[0]!;
		losses.push(loss);
		step += 1;
		$('step').textContent = count(step);
		$('loss').textContent = loss.toFixed(3);
		curve();
	}

	async function train(): Promise<void> {
		const mine = opened;
		training = true;
		go.textContent = 'Pause';
		const began = performance.now();
		let ran = 0;
		const epoch = TRAIN / batch;
		const between = Math.max(8, epoch / 2);
		while (training && mine === opened) {
			learned(await launch(STEP, (step % epoch) * batch, true, ['score']));
			ran += 1;
			$('status').textContent = `${seconds((performance.now() - began) / ran)} a step in this tab`;
			if (step % between === 0) {
				await examine(mine);
				await guess();
				curve();
			}
		}
		if (mine === opened) go.textContent = 'Train';
	}

	/** The timed step: each kernel's time as it comes, then the whole. */
	async function timed({ gpu: on }: Opened, mine: number): Promise<void> {
		const rows = names.map((name) => {
			const fill = h('span', {});
			const figure = h('b', {}, '');
			return { fill, figure, row: h('li', {}, h('span', {}, name), h('span', { class: 'demo-kernel-bar' }, fill), figure) };
		});
		$('kernels').replaceChildren(...rows.map(({ row }) => row));
		const counted: Counters[] = [];
		let score: Ran | undefined;
		for (const i of STEP) {
			const timing = `Timing the first step on the ${on.name}: kernel ${i + 1} of 5`;
			$('status').textContent = timing;
			rows[i]!.figure.textContent = 'running';
			const ran = await launch([i], 0, false, ['score'], undefined, (line) => {
				// The engine's own progress line.
				const cycle = /cycle (\d+)/.exec(line);
				if (cycle && mine === opened) $('status').textContent = `${timing}, cycle ${count(Number(cycle[1]))}`;
			});
			if (mine !== opened) return;
			if (i === 1) score = ran;
			counted.push(ran.launches[0]!.counters);
			const longest = Math.max(...counted.map(clocks));
			counted.forEach((counters, at) => {
				rows[at]!.fill.replaceChildren(breakdown(counters).firstElementChild!);
				rows[at]!.fill.style.width = `${(100 * clocks(counters)) / longest}%`;
				rows[at]!.figure.textContent = `${(clocks(counters) / on.clockMHz).toFixed(2)} µs`;
			});
		}
		const cycles = counted.reduce((sum, counters) => sum + clocks(counters), 0);
		const flops = flopsOf(batch);
		const mfu = (100 * flops) / (2 * on.tf32PerCycle * on.sms * cycles);
		$('mfu').textContent = `${mfu.toPrecision(2)}%`;
		$('time').textContent = `${(cycles / on.clockMHz).toFixed(1)} µs`;
		$('flops').textContent = `${(flops / 1e6).toFixed(1)} million`;
		$('mfu-note').textContent = `MFU is the share of the ${on.name}’s peak the model used: ${(flops / 1e6).toFixed(1)} million operations, out of the ${((2 * on.tf32PerCycle * on.sms * cycles) / 1e9).toFixed(1)} billion its ${on.sms} cores could have done in that time. A network this small leaves the chip idle; a bigger batch uses more of it.`;
		const stalls: Record<string, number> = {};
		for (const counters of counted) for (const [key, value] of Object.entries(counters.stalls)) stalls[key] = (stalls[key] ?? 0) + value;
		$('breakdown').replaceChildren(breakdown({ ...counted[0]!, stalls }));
		learned(score!);
	}

	onLoading((loaded, total) => {
		const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
		$('status').textContent = `Loading the simulator, ${mb(loaded)}${total ? ` of ${mb(total)}` : ''} MB`;
		$('progress').hidden = total === 0;
		($('progress').firstElementChild as HTMLElement).style.width = `${(100 * loaded) / total}%`;
	});

	async function open(): Promise<void> {
		opened += 1;
		const mine = opened;
		training = false;
		step = 0;
		losses.length = 0;
		scores.length = 0;
		go.disabled = true;
		reset.disabled = true;
		go.textContent = 'Train';
		for (const name of ['loss', 'accuracy', 'mfu', 'time', 'flops']) $(name).textContent = '–';
		$('step').textContent = '0';
		$('mfu-note').textContent = '';
		$('breakdown').replaceChildren();
		curve();
		command(root, `lake exe sim site/public/demo/${folder()}/mnist${batch}.json --gpu ${gpu.key}`, 'examples/specs/mnist.cu');
		$('status').textContent = 'Loading the simulator and 1,280 digits';
		try {
			images ??= fetch('/demo/mnist/images.bin').then(async (response) => new Uint8Array(await response.arrayBuffer()));
			const bytes = await images;
			const x = new Float32Array(ROWS * 256);
			for (let i = 0; i < bytes.length; i += 1) x[i] = bytes[i]! / 255;
			seat = await (claimed ??= claim());
			const at = folder();
			const files = [`${at}/mnist${batch}.json`, `${at}/mnist.sass`, `${at}/mnist.elf`, ...['labels', 'w1', 'w2'].map((name) => `kernels/mnist.${name}.bin`)];
			const { answer } = await seat.ask<Opened>({ run: 'open', spec: `/${at}/mnist${batch}.json`, gpu: gpu.key }, files, { 'kernels/mnist.x.bin': new Uint8Array(x.buffer) });
			$('progress').hidden = true;
			if (mine !== opened) return;
			if (answer.error !== undefined) throw new Error(answer.error);
			await timed(answer, mine);
			if (mine !== opened) return;
			await examine(mine);
			if (mine !== opened) return;
			curve();
			$('status').textContent = 'Ready. Every step from here runs the same machine code, without the timing.';
			go.disabled = false;
			reset.disabled = false;
			void guess();
		} catch (error) {
			claimed = undefined;
			if (mine === opened) $('status').textContent = `The simulator stopped: ${(error as Error).message}`;
		}
	}

	// The drawing, and what the network makes of it.
	const bars = Array.from({ length: 10 }, (_, value) => {
		const fill = h('span', {});
		const share = h('b', {}, '');
		return { fill, share, row: h('li', {}, h('strong', {}, String(value)), h('span', { class: 'demo-track' }, fill), share) };
	});
	$('confidence').append(...bars.map(({ row }) => row));
	let guessing = false;
	let again = false;
	async function guess(): Promise<void> {
		if (guessing || go.disabled) {
			again = true;
			return;
		}
		const drawn = digit(pad);
		if (!drawn) return;
		guessing = true;
		const mine = opened;
		try {
			const p = floatsOf((await launch(FORWARD, TRAIN + TEST, true, ['p'], drawn)).buffers.p!);
			if (mine !== opened) return;
			const best = p.slice(0, 10).reduce((top, value, i) => (value > p[top]! ? i : top), 0);
			$('guess').textContent = `It reads ${best}, ${Math.round(100 * p[best]!)}% sure`;
			bars.forEach(({ fill, share, row }, i) => {
				fill.style.width = `${100 * p[i]!}%`;
				share.textContent = `${Math.round(100 * p[i]!)}%`;
				row.classList.toggle('is-best', i === best);
			});
		} finally {
			guessing = false;
			if (again) {
				again = false;
				void guess();
			}
		}
	}

	const ink = pad.getContext('2d', { willReadFrequently: true })!;
	ink.lineCap = 'round';
	ink.lineJoin = 'round';
	ink.lineWidth = 24;
	ink.strokeStyle = '#ffffff';
	let last: [number, number] | undefined;
	const point = (event: PointerEvent): [number, number] => {
		const box = pad.getBoundingClientRect();
		return [((event.clientX - box.left) * pad.width) / box.width, ((event.clientY - box.top) * pad.height) / box.height];
	};
	const stroke = (event: PointerEvent) => {
		if (!last) return;
		const to = point(event);
		ink.beginPath();
		ink.moveTo(...last);
		ink.lineTo(...to);
		ink.stroke();
		last = to;
	};
	pad.addEventListener('pointerdown', (event) => {
		pad.setPointerCapture(event.pointerId);
		last = point(event);
		stroke(event);
	});
	pad.addEventListener('pointermove', stroke);
	pad.addEventListener('pointerup', () => {
		last = undefined;
		void guess();
	});
	$('clear').addEventListener('click', () => {
		ink.clearRect(0, 0, pad.width, pad.height);
		$('guess').textContent = 'The network’s guess';
		for (const { fill, share, row } of bars) {
			fill.style.width = '0';
			share.textContent = '';
			row.classList.remove('is-best');
		}
	});

	go.addEventListener('click', () => {
		if (training) training = false;
		else {
			void train().catch((error: Error) => {
				$('status').textContent = `The simulator stopped: ${error.message}`;
			});
		}
	});
	reset.addEventListener('click', () => void open());
	choice($('batch'), (value) => {
		batch = Number(value);
		void open();
	});
	choice($('gpus'), (key) => {
		gpu = gpuOf(key);
		void open();
	});
	choice($('language'), (value) => {
		$('torch').hidden = value !== 'torch';
		$('jax').hidden = value !== 'jax';
	});
	onTheme(curve);
	addEventListener('resize', curve);

	onceSeen(root, () => void open());
}
