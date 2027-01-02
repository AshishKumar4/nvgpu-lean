// The tensor-core kernels: their matrices as heatmaps, checked, and the run's cost.
import { choice, count, h, onceSeen, onTheme, part } from './dom';
import { bytesOf, heat, timeline, traceOf } from './draw';
import { run, type Run, type SimAnswer, Stopped } from './engine';
import { type Gpu, gpuOf, gpus, type Product, specOf, type Tensor, tensors } from './presets';
import { breakdown, clearest, clocks, counterTable, micros, raceWords, roofline } from './report';
import { command, seconds } from './shared';

/** A product's values out of a buffer of 32-bit words. */
function valuesOf(bytes: Uint8Array<ArrayBuffer>, { rows, cols, at, stride, integer }: Product): Float64Array {
	const words = integer ? new Int32Array(bytes.buffer) : new Float32Array(bytes.buffer);
	const out = new Float64Array(rows * cols);
	for (let i = 0; i < rows; i += 1) for (let j = 0; j < cols; j += 1) out[i * cols + j] = words[i * stride + at + j]!;
	return out;
}

function table(rows: number, cols: number, value: (i: number, j: number) => number): Float64Array {
	const out = new Float64Array(rows * cols);
	for (let i = 0; i < rows; i += 1) for (let j = 0; j < cols; j += 1) out[i * cols + j] = value(i, j);
	return out;
}

const largest = (values: Float64Array): number => values.reduce((most, value) => (Number.isFinite(value) ? Math.max(most, Math.abs(value)) : most), 0);

interface Drawn {
	product: Product;
	a?: Float64Array;
	b?: Float64Array;
	c: Float64Array;
	error: Float64Array;
}

export function startTensor(root: HTMLElement): void {
	const $ = <E extends HTMLElement = HTMLElement>(name: string) => part<E>(root, name);
	const canvas = (name: string) => $<HTMLCanvasElement>(name);
	let tensor: Tensor = tensors[0]!;
	let gpu: Gpu = gpus[0];
	let mended = false;
	let current: Run<SimAnswer> | undefined;
	let redraw = () => {};

	function drawProduct({ product, a, b, c }: Drawn): void {
		const { rows, cols, operands } = product;
		const scale = largest(c) || 1;
		// A cell's side on the page: as large as the panel and a tall product leave room for.
		const across = $('product').clientWidth - 12;
		const cell = Math.max(2, Math.min(rows > 128 ? 3 : 24, Math.floor(480 / rows), Math.floor(across / (cols + (operands?.k ?? 0)))));
		const draw = (name: string, values: Float64Array, height: number, width: number, top: number) => {
			heat(canvas(name), values, height, width, top);
			canvas(name).style.width = `${width * cell}px`;
			canvas(name).style.height = `${height * cell}px`;
		};
		$('product').classList.toggle('has-operands', operands !== undefined);
		if (operands && a && b) {
			draw('a', a, rows, operands.k, largest(a));
			draw('b', b, operands.k, cols, largest(b));
		}
		draw('c', c, rows, cols, scale);
		const marks = ['row', 'column', 'cell'].map((name) => $(name));
		const hide = () => {
			for (const mark of marks) mark.hidden = true;
			$('point').textContent = operands ? 'Point at a cell of C.' : '';
		};
		hide();
		canvas('c').onmouseleave = hide;
		canvas('c').onmousemove = (event) => {
			const i = Math.min(Math.floor(event.offsetY / cell), rows - 1);
			const j = Math.min(Math.floor(event.offsetX / cell), cols - 1);
			if (i < 0 || j < 0) return;
			const place = (mark: HTMLElement, x: number, y: number, width: number, height: number) => {
				mark.hidden = false;
				mark.style.cssText = `left:${x}px;top:${y}px;width:${width}px;height:${height}px`;
			};
			place(marks[2]!, j * cell, i * cell, cell, cell);
			const value = c[i * cols + j]!;
			if (operands) {
				place(marks[0]!, 0, i * cell, operands.k * cell, cell);
				place(marks[1]!, j * cell, 0, cell, operands.k * cell);
			}
			$('point').textContent = operands
				? `C[${i}, ${j}] = ${value}: row ${i} of A times column ${j} of B, ${operands.k} products added up.`
				: `Row ${i}, column ${j}: ${Number(value.toPrecision(6))}`;
		};
	}

	function measured(product: Product, out: Uint8Array<ArrayBuffer>, file: Uint8Array<ArrayBuffer>): Drawn {
		const c = valuesOf(out, product);
		const { operands, rows, cols } = product;
		if (!operands) {
			const right = valuesOf(file, product);
			return { product, c, error: c.map((value, i) => (Object.is(value, right[i]) ? 0 : Math.abs(value - right[i]!))) };
		}
		const { k, a, b } = operands;
		const right = table(rows, cols, (i, j) => {
			let sum = 0;
			for (let l = 0; l < k; l += 1) sum += a(i, l) * b(l, j);
			return sum;
		});
		return { product, c, a: table(rows, k, a), b: table(k, cols, b), error: c.map((value, i) => Math.abs(value - right[i]!)) };
	}

	async function draw(answer: SimAnswer, lines: string[], ms: number): Promise<void> {
		const launch = answer.launches[0]!;
		const out = bytesOf(answer.buffers.out!);
		const file = new Uint8Array(await (await fetch(`/demo/kernels/${tensor.kernel.files[0]}`)).arrayBuffer());
		const drawn = tensor.products.map((product) => measured(product, out, file));
		let shown = drawn[0]!;
		const show = (label: string) => {
			shown = drawn.find(({ product }) => product.label === label)!;
			const { product, error } = shown;
			const wrong = error.reduce((sum, off) => sum + Number(off !== 0), 0);
			const against = product.operands ? 'A × B multiplied out by this page'
				: tensor.id === 'nvfp4' ? 'the PTX interpreter, a second model of the chip' : 'the product worked out separately';
			$('kind').textContent = product.kind;
			$('c-name').textContent = product.label.length > 2 ? 'C' : product.label;
			$('exact').textContent = wrong === 0
				? `All ${count(error.length)} values are exactly those of ${against}.`
				: `${count(wrong)} of ${count(error.length)} values differ from ${against}, by up to ${Math.max(...error)}.`;
			drawProduct(shown);
		};
		$('products').hidden = drawn.length < 2;
		$('products').replaceChildren(...drawn.map(({ product }, i) =>
			h('button', { type: 'button', 'data-value': product.label, 'aria-pressed': String(i === 0) }, product.label)));
		choice($('products'), show);

		const race = clearest(launch.raceRecords);
		$('caught').hidden = race === undefined;
		if (race) {
			const { what, where } = raceWords(race, answer.gpu.sms);
			$('caught').replaceChildren(h('h3', {}, 'The simulator caught it'), h('p', { class: 'demo-what-happened' }, what), h('p', {}, where),
				h('code', {}, launch.races[launch.raceRecords.indexOf(race)]!));
		}

		$('panels').hidden = false;
		const macs = launch.counters.tensorMacs.reduce((sum, [, n]) => sum + n, 0);
		$('stats').replaceChildren(
			h('div', {}, h('dt', {}, `Cycles on the ${answer.gpu.name}`), h('dd', {}, count(clocks(launch.counters)))),
			h('div', {}, h('dt', {}, `At ${(answer.gpu.clockMHz / 1000).toFixed(2)} GHz`), h('dd', {}, `${micros(answer).toFixed(2)} µs`)),
			h('div', {}, h('dt', {}, 'Multiply-adds'), h('dd', {}, count(macs))),
			h('div', {}, h('dt', {}, 'Simulated here in'), h('dd', {}, seconds(ms))));
		const { unqualified } = launch.counters;
		$('caveat').hidden = unqualified.length === 0;
		$('caveat').textContent = `Timing not measured on a real chip yet: ${unqualified.join('; ')}.`;
		$('breakdown').replaceChildren(breakdown(launch.counters));
		$('roofline').replaceChildren(roofline(launch));
		$('counters').replaceChildren(counterTable(launch));
		const trace = traceOf(lines);
		redraw = () => {
			drawProduct(shown);
			const find = timeline(canvas('timeline'), trace, launch.counters.cycles, race?.cycle);
			canvas('timeline').onmousemove = (event) => {
				$('under').textContent = find(event.offsetX, event.offsetY) ?? '';
			};
		};
		show(drawn[0]!.product.label);
		redraw();
	}

	function refuse(why: string, said: string): void {
		$('panels').hidden = true;
		$('caught').hidden = true;
		$('refused').hidden = false;
		$('refused').replaceChildren(h('h3', {}, `The ${gpu.name} refuses this kernel`), h('p', {}, why), h('code', {}, said));
		$('status').textContent = '';
	}

	async function start(): Promise<void> {
		current?.stop();
		const kernel = mended && tensor.mended ? tensor.mended : tensor.kernel;
		const { spec, files } = specOf(kernel, gpu);
		$('lede').textContent = tensor.lede;
		$('mend').hidden = tensor.mended === undefined;
		$('refused').hidden = true;
		$('status').textContent = `Simulating the ${gpu.name}`;
		root.classList.remove('is-running');
		if (tensor.home && gpu.key === 'b300') {
			const said = await (await fetch(`/demo/${files[1]!.replace(/sass$/, 'refused.txt')}`)).text();
			refuse('The B300’s tensor core has no INT8 mode. NVIDIA’s own compiler will not build this kernel for it:', said);
			return;
		}
		root.classList.add('is-running');
		command(root, `lake exe sim site/public/demo${spec} --gpu ${gpu.key}${tensor.races ? ' --races' : ''}`, kernel.source);
		const mine = run({ run: 'sim', spec, gpu: gpu.key, races: tensor.races, trace: tensor.core ?? 0 }, files);
		current = mine;
		try {
			const { answer, lines, ms } = await mine.done;
			if (answer.error !== undefined) {
				refuse(`It was compiled for Blackwell. The ${gpu.name} has no tensor memory and no tcgen05 unit, so the simulator stops instead of guessing.`, answer.error);
				return;
			}
			await draw(answer, lines, ms);
			$('status').textContent = '';
		} catch (error) {
			if (error instanceof Stopped) return;
			$('status').textContent = `The simulator stopped: ${(error as Error).message}`;
		} finally {
			if (current === mine) root.classList.remove('is-running');
		}
	}

	choice($('tabs'), (id) => {
		tensor = tensors.find((entry) => entry.id === id)!;
		mended = false;
		gpu = gpuOf(tensor.home ?? 'b300');
		pressGpu(gpu.key);
		pressMend('race');
		void start();
	});
	const pressGpu = choice($('gpus'), (key) => {
		gpu = gpuOf(key);
		void start();
	});
	const pressMend = choice($('mend'), (value) => {
		mended = value === 'mended';
		void start();
	});
	onTheme(() => redraw());
	addEventListener('resize', () => redraw());

	// The first run waits until the section is near the screen.
	onceSeen(root, () => void start());
}
