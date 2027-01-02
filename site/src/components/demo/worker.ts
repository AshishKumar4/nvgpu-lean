// One simulator: the WebAssembly module of tools/wasm, its files in memory.
import type { FromWorker, ToWorker } from './engine';

interface Simulator {
	ccall(name: string, returns: 'number' | 'string', takes: 'string'[], args: string[]): number | string;
	FS: { mkdirTree(path: string): void; writeFile(path: string, data: Uint8Array): void };
}

const scope = self as unknown as {
	postMessage(message: FromWorker): void;
	onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
};

let simulator: Simulator;
let lines: string[] = [];
const staged = new Set<string>();
// The demo's assets, from the site's root wherever this script is bundled to.
const at = (path: string) => new URL(`/demo/${path}`, self.location.origin).href;

async function fetched(path: string): Promise<Response> {
	const response = await fetch(at(path));
	if (!response.ok) throw new Error(`${path}: ${response.status}`);
	return response;
}

async function compile(bits: number): Promise<WebAssembly.Module> {
	const response = await fetched(`nvgpu${bits}.wasm.gz`);
	const total = Number(response.headers.get('content-length'));
	let loaded = 0;
	const counted = new TransformStream<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>({
		transform(chunk, controller) {
			loaded += chunk.byteLength;
			scope.postMessage({ type: 'loading', loaded, total });
			controller.enqueue(chunk);
		},
	});
	const module = response.body!.pipeThrough(counted).pipeThrough(new DecompressionStream('gzip'));
	return WebAssembly.compileStreaming(new Response(module, { headers: { 'content-type': 'application/wasm' } }));
}

async function start({ bits, compiled: given }: ToWorker & { type: 'start' }): Promise<void> {
	const [{ default: load }, compiled] = await Promise.all([
		import(/* @vite-ignore */ at(`nvgpu${bits}.mjs`)),
		given ?? compile(bits),
	]);
	const say = (line: string) => {
		// Progress goes out as it comes, a trace with the answer.
		if (line.startsWith('nvgpu-lean: ')) scope.postMessage({ type: 'line', line });
		else lines.push(line);
	};
	simulator = await load({
		instantiateWasm(imports: WebAssembly.Imports, done: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void) {
			void WebAssembly.instantiate(compiled, imports).then((instance) => done(instance, compiled));
			return {};
		},
		print: say,
		printErr: say,
	});
	if (simulator.ccall('nvgpu_start', 'number', [], []) !== 0) throw new Error(lines.join('\n'));
	scope.postMessage({ type: 'ready', compiled });
}

async function stage(path: string): Promise<void> {
	if (staged.has(path)) return;
	write(path, new Uint8Array(await (await fetched(path)).arrayBuffer()));
}

function write(path: string, data: Uint8Array): void {
	simulator.FS.mkdirTree(`/${path.slice(0, path.lastIndexOf('/'))}`);
	simulator.FS.writeFile(`/${path}`, data);
	staged.add(path);
}

async function answer({ request, files, data }: ToWorker & { type: 'run' }): Promise<void> {
	await Promise.all(files.map(stage));
	for (const [path, bytes] of Object.entries(data ?? {})) write(path, bytes);
	lines = [];
	const began = performance.now();
	const said = simulator.ccall('nvgpu_answer', 'string', ['string'], [JSON.stringify(request)]) as string;
	const ms = performance.now() - began;
	scope.postMessage({ type: 'answer', answer: JSON.parse(said), lines, ms });
}

scope.onmessage = ({ data }) => {
	(data.type === 'start' ? start(data) : answer(data)).catch((error: unknown) =>
		scope.postMessage({ type: 'failed', message: String(error) }),
	);
};
