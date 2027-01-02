// A run's numbers, in words.
import { count, h } from './dom';
import type { Counters, Launch, Race, Racer, SimAnswer } from './engine';

export const clocks = ({ startCycles, cycles, endCycles }: Counters): number => startCycles + cycles + endCycles;

/** From launch to finish, in microseconds at the GPU's clock. */
export const micros = (answer: SimAnswer): number => clocks(answer.launches[0]!.counters) / answer.gpu.clockMHz;

// Why a warp was not issuing (`NV.Core.Stall`), and what that is in a few words.
const reasons: Record<string, [name: string, meaning: string, color: string]> = {
	longScoreboard: ['Waiting on memory', 'data is still on its way', 'memory'],
	barrier: ['Waiting at the barrier', 'other threads have not arrived', 'sync'],
	shortScoreboard: ['Waiting on a result', 'a slow instruction is finishing', 'compute'],
	wait: ['Fixed pause', 'the gap each instruction leaves', 'pause'],
	fetch: ['Fetching code', 'the next instruction is loading', 'fetch'],
	notSelected: ['Another warp went first', 'one issues per cycle', 'pause'],
	pipe: ['Unit busy', 'the math unit is taken', 'compute'],
	regRead: ['Reading registers', 'operands are being collected', 'compute'],
	mio: ['Memory queue full', 'too many requests at once', 'memory'],
	fence: ['Waiting for a fence', 'earlier writes must land', 'sync'],
	dispatch: ['Tensor core issuing', 'it has the issue slot', 'tensor'],
	sleeping: ['Asleep', 'told to pause', 'pause'],
};

const percent = (part: number, whole: number): string => {
	const value = (100 * part) / whole;
	return value >= 1 ? `${Math.round(value)}%` : '<1%';
};

/** Where the warps' waiting went, the largest first. */
export function breakdown({ stalls }: Counters, most = 4): HTMLElement {
	const total = Object.values(stalls).reduce((sum, value) => sum + value, 0) || 1;
	const rows = Object.entries(stalls).filter(([, value]) => value > 0).sort((a, b) => b[1] - a[1]);
	const shown = rows.slice(0, most).map(([key, value]) => {
		const [name, meaning, color] = reasons[key] ?? [key, '', 'pause'];
		return { name, meaning, color, value };
	});
	const rest = rows.slice(most).reduce((sum, [, value]) => sum + value, 0);
	if (rest > 0) shown.push({ name: 'Everything else', meaning: '', color: 'pause', value: rest });
	return h('div', { class: 'demo-breakdown' },
		h('div', { class: 'demo-bar', role: 'img', 'aria-label': shown.map((row) => `${row.name} ${percent(row.value, total)}`).join(', ') },
			...shown.map((row) => h('span', { style: `flex-grow:${row.value};background:var(--demo-${row.color})` }))),
		h('ul', {}, ...shown.map((row) => h('li', {},
			h('i', { style: `background:var(--demo-${row.color})` }),
			h('span', { class: 'demo-reason' }, row.name, row.meaning !== '' && h('small', {}, row.meaning)),
			h('b', {}, percent(row.value, total))))));
}

const units: Record<string, string> = {
	DRAM: 'Memory chips (HBM)', L2: 'Shared cache (L2)', 'L2 busiest slice': 'Busiest slice of L2', 'busiest GPC link': 'Busiest link to the cores',
	issue: 'Issuing instructions', tensor: 'Tensor core multiplies', 'tensor operands': 'Tensor core reads',
};

/** How much of the run each unit needed at its full rate: a roofline, the tallest bar the limit. */
export function roofline({ resources, counters }: Launch): HTMLElement {
	const rows = Object.entries(resources).filter(([, need]) => need > 0).sort((a, b) => b[1] - a[1]).slice(0, 6);
	const [top, need] = rows[0] ?? ['none', 0];
	const name = (key: string) => units[key] ?? key.replace(/ pipe$/, ' unit');
	const limited = 2 * need >= counters.cycles;
	return h('div', { class: 'demo-roofline' },
		h('p', {}, limited
			? `The limit is ${name(top).toLowerCase()}: busy for ${percent(need, counters.cycles)} of the run.`
			: 'No unit is the limit: even the busiest sits idle more than half the run. The time goes to waiting.'),
		h('ul', {}, ...rows.map(([key, value]) => h('li', {},
			h('span', {}, name(key)),
			h('span', { class: 'demo-track' }, h('span', { style: `width:${Math.max(0.6, (100 * value) / counters.cycles)}%` })),
			h('b', {}, percent(value, counters.cycles))))));
}

const hex = (value: number): string => `0x${value.toString(16)}`;

const racer = ({ warp, async }: Racer): string => (async === null ? `warp ${warp}` : `an operation warp ${warp} had started`);
const upper = (text: string): string => text[0]!.toUpperCase() + text.slice(1);

/** A race in plain words: who, what, where and when. */
export function raceWords(race: Race, sms: number): { what: string; where: string } {
	const memory = `${race.shared ? 'shared' : 'global'} memory at ${hex(race.addr)}`;
	const [first, second] = [racer(race.first), racer(race.second)];
	const at = `cycle ${count(race.cycle)}`;
	// What runs beside the warps is not waited for by being earlier in the program.
	const what: Record<string, string> = race.first.async !== null ? {
		'write after read': `${upper(second)} wrote ${memory} at ${at} while ${first} could still be reading it.`,
		'read after write': `${upper(second)} read ${memory} at ${at} while ${first} could still be writing it.`,
		'write after write': `${upper(second)} wrote ${memory} at ${at} while ${first} could still be writing it.`,
	} : {
		'write after read': `${upper(first)} read ${memory} without waiting for ${second}, which wrote it at ${at}.`,
		'read after write': `${upper(second)} read ${memory} at ${at} without waiting for ${first}, which was writing it.`,
		'write after write': `${upper(first)} and ${second} both wrote ${memory}, the second at ${at}, in no fixed order.`,
	};
	return {
		what: what[race.kind] ?? `${upper(second)} at ${at}: ${race.kind}, ${memory}.`,
		where: `Thread block ${race.cta}, on core (SM) ${race.sm} of ${sms}.`,
	};
}

/** The race to show first: one between two warps or a warp and the hardware. */
export const clearest = (races: Race[]): Race | undefined =>
	races.find(({ first, second }) => first.warp !== second.warp || first.async !== second.async) ?? races[0];

export function counterTable({ counters, report }: Launch): HTMLElement {
	const rows: [string, string][] = [
		['Warp instructions', count(counters.instExecuted)],
		['Global memory', `${count(counters.globalLoads)} loads, ${count(counters.globalStores)} stores`],
		['Shared memory', `${count(counters.sharedLoads)} loads, ${count(counters.sharedStores)} stores`],
		['L2 sectors', `${count(counters.l2HitSectors)} hits, ${count(counters.l2MissSectors)} misses`],
		['HBM', `${count(counters.dramReadBytes)} bytes read, ${count(counters.dramWriteBytes)} written`],
		...counters.tensorMacs.map(([bits, macs]): [string, string] => [`${bits}-bit multiply-adds`, count(macs)]),
		['Control hazards', count(counters.hazards)],
	];
	return h('div', {}, h('table', {}, h('tbody', {}, ...rows.map(([name, value]) => h('tr', {}, h('th', { scope: 'row' }, name), h('td', {}, value))))),
		h('pre', {}, report.trimEnd()));
}
