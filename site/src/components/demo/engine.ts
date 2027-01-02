// The simulator, in workers: each runs the WebAssembly module (tools/wasm) and answers one request at a time.
// The module is fetched and compiled once; later workers, and the one started after a stop, reuse it.

export interface Counters {
	startCycles: number;
	cycles: number;
	endCycles: number;
	instExecuted: number;
	hazards: number;
	globalLoads: number;
	globalStores: number;
	sharedLoads: number;
	sharedStores: number;
	gmmaInsts: number;
	smActiveMax: number;
	globalLdSectors: number;
	globalStSectors: number;
	sharedWavefronts: number;
	sharedBankConflicts: number;
	l2HitSectors: number;
	l2MissSectors: number;
	dramReadBytes: number;
	dramWriteBytes: number;
	stalls: Record<string, number>;
	tensorMacs: [number, number][];
	unqualified: string[];
}

export interface Racer {
	warp: number;
	lane: number;
	/** The byte offset of the asynchronous instruction that made the access for the warp, if one did. */
	async: number | null;
}

export interface Race {
	kind: string;
	shared: boolean;
	addr: number;
	cycle: number;
	sm: number;
	cta: number;
	first: Racer;
	second: Racer;
}

export interface Launch {
	name: string;
	counters: Counters;
	resources: Record<string, number>;
	report: string;
	hazards: string[];
	races: string[];
	raceRecords: Race[];
}

export interface SimAnswer {
	gpu: { key: string; name: string; target: string; sms: number; clockMHz: number };
	launches: Launch[];
	buffers: Record<string, string>;
	mismatches: string[];
	unwritten: [string, [number, number][]][] | null;
	error?: undefined;
}

export interface Schedule {
	steps?: number;
	buffers?: Record<string, string>;
	error?: string;
	stuck?: string[];
}

export interface PtxAnswer {
	stage: 'parse' | 'check' | 'checked' | 'ran';
	message?: string;
	diags?: { line: number; message: string }[];
	audit?: { ok: boolean; why: string; steps: number };
	roundRobin?: Schedule;
	schedules?: Schedule[];
	error?: undefined;
}

export interface SimRequest {
	run: 'sim';
	spec: string;
	gpu: string;
	races?: boolean;
	unwritten?: boolean;
	/** The SM to trace. */
	trace?: number;
}

export interface PtxRequest {
	run: 'ptx';
	source: string;
	spec?: string;
	schedules?: number;
	fuel?: number;
}

export type ToWorker =
	| { type: 'start'; bits: 64 | 32; compiled?: WebAssembly.Module }
	| { type: 'run'; request: object; files: string[]; data?: Record<string, Uint8Array<ArrayBuffer>> };

export type FromWorker =
	| { type: 'loading'; loaded: number; total: number }
	| { type: 'ready'; compiled: WebAssembly.Module }
	| { type: 'line'; line: string }
	| { type: 'answer'; answer: unknown; lines: string[]; ms: number }
	| { type: 'failed'; message: string };

export interface Answered<A> {
	answer: A | { error: string };
	/** What the run wrote to standard error: the issues of the SM it traces. */
	lines: string[];
	ms: number;
}

export class Stopped extends Error {}

// 64-bit memory: a module whose one memory is addressed by i64. Without it, the slower 32-bit build runs.
const memory64 = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]));

let compiled: WebAssembly.Module | undefined;
let first: Promise<Worker> | undefined;
const loading = new Set<(loaded: number, total: number) => void>();
const idle: Worker[] = [];

/** Hears the module's download, bytes so far and in all. */
export function onLoading(listener: (loaded: number, total: number) => void): void {
	loading.add(listener);
}

function spawn(): Promise<Worker> {
	const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
	return new Promise((resolve, reject) => {
		const failed = (message: string) => {
			worker.terminate();
			reject(new Error(message));
		};
		worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
			if (data.type === 'loading') for (const listener of loading) listener(data.loaded, data.total);
			if (data.type === 'failed') failed(data.message);
			if (data.type === 'ready') {
				compiled = data.compiled;
				resolve(worker);
			}
		};
		worker.onerror = (event) => failed(event.message);
		worker.postMessage({ type: 'start', bits: memory64 ? 64 : 32, compiled } satisfies ToWorker);
	});
}

/** A worker with its simulator started. The first fetches and compiles the module, and the rest wait for it. */
async function born(): Promise<Worker> {
	if (first) {
		await first;
		return spawn();
	}
	first = spawn();
	first.catch(() => (first = undefined));
	return first;
}

/** What a worker answers a request. One that failed has ended: a module that failed is not asked again. */
function asked(worker: Worker, message: ToWorker & { type: 'run' }, heard?: (line: string) => void): Promise<Answered<never>> {
	return new Promise((resolve, reject) => {
		const failed = (why: string) => {
			worker.terminate();
			reject(new Error(why));
		};
		worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
			if (data.type === 'line') heard?.(data.line);
			if (data.type === 'failed') failed(data.message);
			if (data.type === 'answer') resolve(data as unknown as Answered<never>);
		};
		worker.onerror = (event) => failed(event.message);
		worker.postMessage(message);
	});
}

/** A simulator of one's own, for requests that go on from each other (`open`, then `step`), answered in turn. */
export interface Seat {
	/** `data`: files written under /demo's paths before the request, each time. `heard`: the run's progress. */
	ask<A>(request: object, files: string[], data?: Record<string, Uint8Array<ArrayBuffer>>, heard?: (line: string) => void): Promise<Answered<A>>;
}

export async function claim(): Promise<Seat> {
	const worker = await born();
	let last: Promise<unknown> = Promise.resolve();
	return {
		ask: (request, files, data, heard) => {
			const answer = last.then(() => asked(worker, { type: 'run', request, files, data }, heard));
			last = answer.catch(() => {});
			return answer;
		},
	};
}

export interface Run<A> {
	done: Promise<Answered<A>>;
	/** Ends the run: the module has one thread, so its worker is ended with it. */
	stop: () => void;
}

/** Ask the simulator. `files` are the paths under /demo/ the request reads. */
export function run(request: SimRequest, files: string[]): Run<SimAnswer>;
export function run(request: PtxRequest, files: string[]): Run<PtxAnswer>;
export function run(request: SimRequest | PtxRequest, files: string[]): Run<never> {
	let worker: Worker | undefined;
	let stopped = false;
	let end!: (reason: Stopped) => void;
	const cut = new Promise<never>((_, reject) => (end = reject));
	const answer = async (): Promise<Answered<never>> => {
		const given = idle.pop() ?? (await born());
		if (stopped) {
			idle.push(given);
			return cut;
		}
		worker = given;
		const got = await asked(given, { type: 'run', request, files });
		worker = undefined;
		idle.push(given);
		return got;
	};
	return {
		done: Promise.race([answer(), cut]),
		stop: () => {
			stopped = true;
			worker?.terminate();
			end(new Stopped());
		},
	};
}
