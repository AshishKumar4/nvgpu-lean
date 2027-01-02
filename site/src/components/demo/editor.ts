// The PTX editor: each edit read, type-checked, audited for races and run under several thread orders.
import { choice, count, h, onceSeen, part } from './dom';
import { bytesOf } from './draw';
import { type PtxAnswer, run, type Run, type Schedule, Stopped } from './engine';
import { type Listing, listings } from './presets';
import { colored } from './ptx';
import { command, seconds } from './shared';

const SCHEDULES = 8;

/** The line a message of the PTX reader, checker or interpreter names. */
const lineOf = (message: string): number | undefined => {
	const found = /\bline (\d+)\b/.exec(message);
	return found ? Number(found[1]) : undefined;
};

export function startEditor(root: HTMLElement): void {
	const $ = <E extends HTMLElement = HTMLElement>(name: string) => part<E>(root, name);
	const area = $<HTMLTextAreaElement>('source');
	const bug = $<HTMLButtonElement>('bug');
	const sources = new Map<string, string>();
	let listing: Listing = listings[0]!;
	let expected: Uint8Array<ArrayBuffer>;
	let current: Run<PtxAnswer> | undefined;
	let later: ReturnType<typeof setTimeout> | undefined;

	const original = () => sources.get(listing.id)!;
	const out = (line: string) => line.replace(/^(\s*)/, '$1// ');
	const has = (line: string) => area.value.split('\n').includes(line);

	function color(marked = new Map<number, string>()): void {
		$('colored').innerHTML = colored(area.value, marked);
		$('lines').innerHTML = area.value.split('\n').map((_, i) => (marked.has(i + 1) ? `<mark>${i + 1}</mark>` : i + 1)).join('\n');
		const cut = listing.wait.every((line) => has(out(line)));
		const whole = listing.wait.every(has);
		bug.disabled = !cut && !whole;
		bug.textContent = cut ? 'Restore the fix' : 'Inject race bug';
		bug.setAttribute('aria-pressed', String(cut));
	}

	const cell = (words: ArrayLike<number>, right: ArrayLike<number>): number => {
		let wrong = 0;
		for (let i = 0; i < right.length; i += 1) if (!Object.is(words[i], right[i])) wrong += 1;
		return wrong;
	};
	const wordsOf = (bytes: Uint8Array<ArrayBuffer>) => (listing.integer ? new Uint32Array(bytes.buffer) : new Float32Array(bytes.buffer));

	/** A schedule as a chip: its one number, or how many of its numbers are wrong. */
	function chip(schedule: Schedule, i: number): HTMLElement {
		const order = `Thread order ${i + 1}`;
		if (!schedule.buffers) return h('li', { class: 'is-wrong', title: schedule.error ?? '' }, h('small', {}, order), 'Stuck');
		const words = wordsOf(bytesOf(schedule.buffers.out!));
		const wrong = cell(words, wordsOf(expected));
		const text = words.length === 1 ? count(words[0]!) : wrong === 0 ? 'All right' : `${count(wrong)} wrong`;
		return h('li', { class: wrong === 0 ? 'is-right' : 'is-wrong' }, h('small', {}, order), text);
	}

	function show(answer: PtxAnswer, ms: number): void {
		const marked = new Map<number, string>();
		const mark = (message: string, line = lineOf(message)) => line !== undefined && marked.set(line, message);
		const verdict = (kind: 'right' | 'wrong', title: string, ...lines: string[]) =>
			$('verdict').replaceChildren(h('div', { class: `demo-verdict is-${kind}` }, h('h3', {}, title), ...lines.map((line) => h('p', {}, line))));
		$('output').replaceChildren();
		if (answer.stage === 'parse') {
			mark(answer.message!);
			verdict('wrong', 'This is not PTX yet', answer.message!);
		} else if (answer.stage === 'check') {
			for (const { line, message } of answer.diags!) mark(message, line);
			verdict('wrong', 'Type error', ...answer.diags!.slice(0, 4).map(({ line, message }) => `Line ${line}: ${message}`));
		} else {
			const { ok, why } = answer.audit!;
			const schedules = answer.schedules!;
			if (ok) verdict('right', 'No race', 'Every thread waits for what it reads.');
			else {
				mark(why);
				verdict('wrong', why.includes('data race') ? 'Race caught' : 'The run failed', `${why[0]!.toUpperCase()}${why.slice(1)}.`);
			}
			const stuck = schedules.find(({ stuck: where }) => where && where.length > 0);
			$('output').replaceChildren(
				h('h3', {}, `The output, under ${schedules.length} random thread orders`),
				h('ul', { class: 'demo-chips' }, ...schedules.map(chip)),
				stuck ? h('p', { class: 'demo-note' }, `${stuck.error}. ${stuck.stuck![0]}.`) : h('p', { class: 'demo-note' },
					ok ? 'The answer never depends on which thread runs first.' : 'A race can still give the right answer. That is what makes it hard to find.'),
				h('p', { class: 'demo-note' }, `Checked and run in ${seconds(ms)}.`));
		}
		color(marked);
	}

	async function check(): Promise<void> {
		current?.stop();
		$('status').textContent = 'Checking';
		const mine = run({ run: 'ptx', source: area.value, spec: `/ptx/${listing.id}.json`, schedules: SCHEDULES, fuel: 200000 }, listing.files);
		current = mine;
		try {
			const { answer, ms } = await mine.done;
			$('status').textContent = '';
			if (answer.error !== undefined) {
				$('verdict').replaceChildren(h('div', { class: 'demo-verdict is-wrong' }, h('h3', {}, 'It cannot be launched'), h('p', {}, answer.error)));
				$('output').replaceChildren();
			} else show(answer, ms);
		} catch (error) {
			if (!(error instanceof Stopped)) $('status').textContent = `The simulator stopped: ${(error as Error).message}`;
		}
	}

	async function open(next: Listing): Promise<void> {
		listing = next;
		$('lede').textContent = next.lede;
		command(root, next.command);
		const [source, right] = await Promise.all([
			sources.get(next.id) ?? fetch(`/demo/ptx/${next.id}.ptx`).then((response) => response.text()),
			fetch(`/demo/ptx/${next.id}.expected.bin`).then((response) => response.arrayBuffer()),
		]);
		sources.set(next.id, source);
		if (listing !== next) return;
		expected = new Uint8Array(right);
		area.value = source;
		color();
		void check();
	}

	area.addEventListener('input', () => {
		color();
		clearTimeout(later);
		later = setTimeout(() => void check(), 400);
	});
	area.addEventListener('keydown', (event) => {
		if (event.key !== 'Tab' || event.shiftKey) return;
		event.preventDefault();
		area.setRangeText('  ', area.selectionStart, area.selectionEnd, 'end');
		area.dispatchEvent(new Event('input'));
	});
	/** Scrolls the source to its wait. */
	function reveal(): void {
		const lines = area.value.split('\n');
		const at = lines.findIndex((line) => listing.wait.some((one) => line === one || line === out(one)));
		const text = area.closest('.demo-text')!;
		text.scrollTo({
			top: (at / lines.length) * text.scrollHeight - text.clientHeight / 2,
			behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth',
		});
	}

	bug.addEventListener('click', () => {
		const cut = bug.getAttribute('aria-pressed') === 'true';
		area.value = area.value.split('\n').map((line) => {
			const wait = listing.wait.find((one) => line === (cut ? out(one) : one));
			return wait === undefined ? line : cut ? wait : out(wait);
		}).join('\n');
		color();
		reveal();
		clearTimeout(later);
		void check();
	});
	$('reset').addEventListener('click', () => {
		area.value = original();
		color();
		void check();
	});
	choice($('tabs'), (id) => void open(listings.find((entry) => entry.id === id)!));

	onceSeen(root, () => void open(listing));
}
