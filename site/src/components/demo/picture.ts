// The picture kernel: run it, draw what came out, and say what went wrong and where the time went.
import { choice, count, h, onTheme, part } from './dom';
import { bytesOf, paint, paintWrong, timeline, traceOf, wrongPixels } from './draw';
import { type Answered, onLoading, ready, run, type Run, type SimAnswer, Stopped } from './engine';
import { type Gpu, gpuOf, gpus, picture, specOf } from './presets';
import { breakdown, clearest, clocks, micros, raceWords } from './report';
import { command, seconds } from './shared';

interface Ran {
	answer: SimAnswer;
	lines: string[];
	ms: number;
}

async function pixels(name: string): Promise<Uint8Array> {
	return new Uint8Array(await (await fetch(`/demo/kernels/${name}`)).arrayBuffer());
}

export function startPicture(root: HTMLElement): void {
	const $ = <E extends HTMLElement = HTMLElement>(name: string) => part<E>(root, name);
	const canvas = (name: string) => $<HTMLCanvasElement>(name);
	const { size } = picture;
	const answers = new Map<string, Ran>();
	let broken = false;
	let gpu: Gpu = gpus[0];
	let current: Run<SimAnswer> | undefined;
	let redraw = () => {};
	let expected: Uint8Array;
	let loaded: Promise<void> | undefined;

	const images = () => (loaded ??= Promise.all([pixels('rotate.in.bin'), pixels('rotate.expected.bin')]).then(([input, right]) => {
		expected = right;
		paint(canvas('input'), input, size);
		const blank = new Uint8Array(input.length);
		paint(canvas('output'), blank, size);
		paintWrong(canvas('wrong'), right, [], size);
	}));

	const status = $('status');
	const progress = $('progress');
	const bar = progress.firstElementChild as HTMLElement;
	const say = (text: string, share?: number) => {
		status.textContent = text;
		progress.hidden = share === undefined;
		bar.style.width = `${100 * (share ?? 0)}%`;
	};
	onLoading((loaded, total) => {
		const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
		say(total ? `Loading the simulator, ${mb(loaded)} of ${mb(total)} MB` : `Loading the simulator, ${mb(loaded)} MB`, total ? loaded / total : 0);
	});
	// The engine's own progress line.
	const heard = (line: string) => {
		const found = /cycle (\d+), (\d+) of (\d+) CTAs done/.exec(line);
		if (found) say(`Cycle ${count(Number(found[1]))}, ${found[2]} of ${found[3]} blocks done`, Number(found[2]) / Number(found[3]));
	};

	const ask = (on: Gpu, race: boolean, trace: boolean, progressed?: (line: string) => void): Run<SimAnswer> => {
		const { spec, files } = specOf(race ? picture.broken : picture.fixed, on);
		return run({ run: 'sim', spec, gpu: on.key, races: true, trace }, files, progressed);
	};
	const keep = (on: Gpu, race: boolean, { answer, lines, ms }: Answered<SimAnswer>): Ran => {
		if (answer.error !== undefined) throw new Error(answer.error);
		const ran = { answer, lines, ms };
		answers.set(`${on.key} ${race}`, ran);
		return ran;
	};

	function draw({ answer, lines, ms }: Ran): void {
		const launch = answer.launches[0]!;
		const got = bytesOf(answer.buffers.out!);
		const wrong = wrongPixels(got, expected);
		const race = clearest(launch.raceRecords);
		root.classList.toggle('is-broken', wrong.length > 0);
		paint(canvas('output'), got, size);
		paintWrong(canvas('wrong'), expected, wrong, size);
		$('verdict').textContent = wrong.length === 0 ? 'upright, every pixel right' : 'pixels stored before they were loaded';
		$('wrong-count').textContent = `${count(wrong.length)} of ${count(size * size)}`;

		const caught = $('caught');
		caught.hidden = race === undefined;
		if (race) {
			const { what, where } = raceWords(race, answer.gpu.sms);
			caught.replaceChildren(
				h('h2', {}, 'The simulator caught it'),
				h('p', { class: 'demo-what-happened' }, what),
				h('p', {}, `${where} ${count(launch.raceRecords.length)} such races reported; each core keeps its first 16.`),
				h('code', {}, launch.races[launch.raceRecords.indexOf(race)]!));
		}

		$('panels').hidden = false;
		$('stats').replaceChildren(
			h('div', {}, h('dt', {}, `Cycles on the ${answer.gpu.name}`), h('dd', {}, count(clocks(launch.counters)))),
			h('div', {}, h('dt', {}, `At ${(answer.gpu.clockMHz / 1000).toFixed(2)} GHz`), h('dd', {}, `${micros(answer).toFixed(2)} µs`)),
			h('div', {}, h('dt', {}, 'Simulated here in'), h('dd', {}, seconds(ms))));
		$('breakdown').replaceChildren(breakdown(launch.counters));
		const trace = traceOf(lines);
		// The drawn block is the first on SM 0.
		const here = launch.raceRecords.find((record) => record.sm === 0);
		$('race-key').hidden = here === undefined;
		redraw = () => {
			paintWrong(canvas('wrong'), expected, wrong, size);
			const find = timeline(canvas('timeline'), trace, launch.counters.cycles, here?.cycle);
			canvas('timeline').onmousemove = (event) => {
				$('under').textContent = find(event.offsetX, event.offsetY) ?? '';
			};
		};
		redraw();
		command(root, `lake exe sim site/public/demo${specOf(broken ? picture.broken : picture.fixed, gpu).spec} --gpu ${gpu.key} --races`, picture.fixed.source);
		say(`${count(launch.counters.instExecuted)} warp instructions simulated`);
	}

	async function show(): Promise<void> {
		current?.stop();
		$('toggle').setAttribute('aria-pressed', String(broken));
		$('toggle').textContent = broken ? 'Put the wait back' : 'Delete the wait';
		root.classList.toggle('is-cut', broken);
		const [on, race] = [gpu, broken];
		let ran = answers.get(`${on.key} ${race}`);
		root.classList.toggle('is-running', ran === undefined);
		void images();
		if (!ran) {
			current = ask(on, race, true, heard);
			try {
				ready().then(() => say(`Simulating the ${on.name}`, 0), () => {});
				ran = keep(on, race, await current.done);
			} catch (error) {
				if (error instanceof Stopped) return;
				say(`The simulator stopped: ${(error as Error).message}`);
				return;
			} finally {
				if (on === gpu && race === broken) root.classList.remove('is-running');
			}
		}
		await images();
		if (on === gpu && race === broken) draw(ran);
	}

	const press = choice($('gpus'), (key) => {
		gpu = gpuOf(key);
		void show();
	});
	$('toggle').addEventListener('click', () => {
		broken = !broken;
		void show();
	});

	$('compare').addEventListener('click', async () => {
		const button = $<HTMLButtonElement>('compare');
		button.disabled = true;
		const rows = gpus.map((on) => {
			const fill = h('div', { class: 'demo-compare-bar' });
			const figure = h('b', {}, 'running');
			const row = h('li', {}, h('button', { type: 'button' }, h('strong', {}, on.name), h('small', {}, on.year)), fill, figure);
			row.firstElementChild!.addEventListener('click', () => {
				gpu = on;
				press(on.key);
				void show();
			});
			return { on, fill, figure, row };
		});
		$('bars').replaceChildren(...rows.map(({ row }) => row));
		const done = new Map<Gpu, Ran>();
		const scale = () => {
			const slowest = Math.max(...[...done.values()].map(({ answer }) => micros(answer)));
			for (const { on, fill, figure } of rows) {
				const ran = done.get(on);
				if (!ran) continue;
				const { counters } = ran.answer.launches[0]!;
				fill.replaceChildren(breakdown(counters).firstElementChild!);
				fill.style.width = `${(100 * micros(ran.answer)) / slowest}%`;
				figure.textContent = `${micros(ran.answer).toFixed(2)} µs, ${count(clocks(counters))} cycles`;
			}
		};
		await Promise.all(rows.map(async ({ on, figure }) => {
			try {
				done.set(on, answers.get(`${on.key} false`) ?? keep(on, false, await ask(on, false, true).done));
				scale();
			} catch (error) {
				figure.textContent = (error as Error).message;
			}
		}));
		button.disabled = false;
	});

	onTheme(() => redraw());
	addEventListener('resize', () => redraw());

	// The simulator loads and the first run starts as the demo nears the screen.
	const near = new IntersectionObserver((entries) => {
		if (!entries.some((entry) => entry.isIntersecting)) return;
		near.disconnect();
		void show();
	}, { rootMargin: '300px' });
	near.observe(root);
}
