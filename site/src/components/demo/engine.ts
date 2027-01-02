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

interface Job {
	message: ToWorker & { type: 'run' };
	progress?: (line: string) => void;
	resolve: (value: Answered<never>) => void;
	reject: (reason: Error) => void;
}

// 64-bit memory: a module whose one memory is addressed by i64. Without it, the slower 32-bit build runs.
const memory64 = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]));

let compiled: WebAssembly.Module | undefined;
let first: Promise<void> | undefined;
const loading = new Set<(loaded: number, total: number) => void>();
const idle: Worker[] = [];
const queue: Job[] = [];
const running = new Map<Job, Worker>();
let workers = 0;
// A GPU to a worker when four are compared; each holds a simulator of its own in memory.
const most = Math.min(4, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)));

export function onLoading(listener: (loaded: number, total: number) => void): void {
	loading.add(listener);
}

/** A worker with its simulator started. */
function born(): Promise<Worker> {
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

async function start(): Promise<void> {
	workers += 1;
	try {
		idle.push(await born());
	} catch (error) {
		workers -= 1;
		throw error;
	}
}

/** The first worker's start, which fetches and compiles the module. */
export function ready(): Promise<void> {
	first ??= start();
	return first;
}

function next(): void {
	while (queue.length > 0 && idle.length > 0) hand(idle.pop()!, queue.shift()!);
	for (let wanted = Math.min(queue.length, most - workers); wanted > 0; wanted -= 1) {
		start().then(next, (error) => queue.shift()?.reject(error));
	}
}

function hand(worker: Worker, job: Job): void {
	running.set(job, worker);
	// A module that failed is not asked again.
	const broken = (message: string) => {
		running.delete(job);
		worker.terminate();
		workers -= 1;
		job.reject(new Error(message));
		next();
	};
	worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
		if (data.type === 'line') job.progress?.(data.line);
		if (data.type === 'failed') broken(data.message);
		if (data.type !== 'answer') return;
		running.delete(job);
		idle.push(worker);
		job.resolve(data as unknown as Answered<never>);
		next();
	};
	worker.onerror = (event) => broken(event.message);
	worker.postMessage(job.message);
}

/** A simulator of one's own, for requests that go on from each other (`open`, then `step`), answered in turn. */
export interface Seat {
	/** `data`: files written under /demo's paths before the request, each time. */
	ask<A>(request: object, files: string[], data?: Record<string, Uint8Array<ArrayBuffer>>, heard?: (line: string) => void): Promise<Answered<A>>;
}

export async function claim(): Promise<Seat> {
	await ready();
	const worker = await born();
	let last: Promise<unknown> = Promise.resolve();
	const one = (message: ToWorker, heard?: (line: string) => void) => new Promise<Answered<never>>((resolve, reject) => {
		worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
			if (data.type === 'line') heard?.(data.line);
			if (data.type === 'answer') resolve(data as unknown as Answered<never>);
			if (data.type === 'failed') reject(new Error(data.message));
		};
		worker.onerror = (event) => reject(new Error(event.message));
		worker.postMessage(message);
	});
	return {
		ask: (request, files, data, heard) => {
			const answer = last.then(() => one({ type: 'run', request, files, data }, heard));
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
export function run(request: SimRequest, files: string[], progress?: (line: string) => void): Run<SimAnswer>;
export function run(request: PtxRequest, files: string[], progress?: (line: string) => void): Run<PtxAnswer>;
export function run(request: SimRequest | PtxRequest, files: string[], progress?: (line: string) => void): Run<never> {
	let job: Job;
	const done = new Promise<Answered<never>>((resolve, reject) => {
		job = { message: { type: 'run', request, files }, progress, resolve, reject };
		queue.push(job);
	});
	ready().then(next, (error) => job.reject(error));
	return {
		done,
		stop: () => {
			const waiting = queue.indexOf(job);
			if (waiting >= 0) queue.splice(waiting, 1);
			const worker = running.get(job);
			if (worker) {
				worker.terminate();
				running.delete(job);
				workers -= 1;
			}
			job.reject(new Stopped());
			next();
		},
	};
}
