// The WebAssembly module's answers against the native simulator's (native.sh), on every kernel of the demo and every GPU
// it is offered on: the same report to the cycle, the same races, the expected outputs. Then the PTX kernels, as they
// are and with their waits taken out. Usage: node tools/wasm/smoke.mjs 64|32 NATIVE
import { readFileSync, readdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

const [bits, native] = process.argv.slice(2);
const demo = new URL('../../site/public/demo/', import.meta.url);
const file = (path) => readFileSync(new URL(path, demo));
const gpus = { 'a100-80': 'sm_80', h100: 'sm_90a', b200: 'sm_100a', b300: 'sm_103a' };

let failed = 0;
const fail = (what) => {
	failed += 1;
	console.log(`FAIL ${what}`);
};

// The module's file is one line, which Node would print before the error.
process.on('uncaughtException', (error) => {
	const what = error instanceof WebAssembly.Exception ? `${module.getExceptionMessage(error).join(': ')}\n${error.stack}` : error?.stack ?? error;
	console.log(`FAIL ${String(what).slice(0, 4000)}\n${said.join('\n').slice(-4000)}`);
	process.exit(1);
});

let said = [];
const { default: load } = await import(new URL(`nvgpu${bits}.mjs`, demo));
let began = performance.now();
const module = await load({
	instantiateWasm(imports, done) {
		WebAssembly.instantiate(gunzipSync(file(`nvgpu${bits}.wasm.gz`)), imports).then(({ instance, module: compiled }) => done(instance, compiled));
		return {};
	},
	printErr: (line) => said.push(line),
	print: (line) => said.push(line),
});
console.log(`loaded in ${(performance.now() - began).toFixed(0)} ms`);
began = performance.now();
if (module.ccall('nvgpu_start', 'number', [], []) !== 0) throw new Error(said.join('\n'));
console.log(`started in ${(performance.now() - began).toFixed(0)} ms`);

const ask = (request) => {
	said = [];
	const t = performance.now();
	const answer = JSON.parse(module.ccall('nvgpu_answer', 'string', ['string'], [JSON.stringify(request)]));
	return { ...answer, ms: performance.now() - t };
};
const put = (path, data) => {
	module.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
	module.FS.writeFile(path, data);
};

for (const entry of readdirSync(new URL('kernels/', demo), { recursive: true, withFileTypes: true })) {
	if (!entry.isFile()) continue;
	const path = `${entry.parentPath}/${entry.name}`.slice(new URL('kernels/', demo).pathname.length).replace(/^\//, '');
	put(`/kernels/${path}`, file(`kernels/${path}`));
}

for (const [gpu, target] of Object.entries(gpus)) {
	for (const name of readdirSync(new URL(`kernels/${target}/`, demo)).filter((entry) => entry.endsWith('.json')).map((entry) => entry.slice(0, -5))) {
		const what = `${name} on the ${gpu}`;
		const spec = `/kernels/${target}/${name}.json`;
		const answer = ask({ run: 'sim', spec, gpu, races: !name.startsWith('mnist') });
		if (answer.error) {
			fail(`${what}: ${answer.error}`);
			continue;
		}
		const expected = readFileSync(`${native}/${gpu}-${name}.txt`, 'utf8');
		const races = answer.launches.flatMap((launch) => launch.races);
		for (const { report } of answer.launches) if (!expected.includes(report)) fail(`${what}: not the native report\n${report}\n${expected}`);
		for (const race of races) if (!expected.includes(race)) fail(`${what}: the native run has no race ${race}`);
		const found = expected.split('\n').filter((line) => line.startsWith('  race ')).length;
		if (found !== races.length) fail(`${what}: ${races.length} races, the native run ${found}`);
		if (name.endsWith('_race') !== found > 0) fail(`${what}: ${found} races`);
		if (name !== 'rotate_race' && answer.mismatches.length > 0) fail(`${what}: ${answer.mismatches}`);
		if (name === 'rotate_race' && answer.mismatches.length === 0) fail(`${what}: the picture came out right`);
		const sum = (key) => answer.launches.reduce((total, { counters }) => total + counters[key], 0);
		console.log(`${what}: ${sum('cycles')} active cycles, ${sum('instExecuted')} instructions, ${found} races, ${answer.ms.toFixed(0)} ms`);
		if (gpu !== 'b300' || name.startsWith('mnist')) continue;
		const unchecked = ask({ run: 'sim', spec, gpu });
		console.log(`  without the race check: ${unchecked.ms.toFixed(0)} ms`);
		const traced = ask({ run: 'sim', spec, gpu, races: true, unwritten: true, trace: name === 'tcgen05_pair' ? 10 : 0 });
		if (traced.launches[0].report !== answer.launches[0].report) fail(`${what}: the trace changes the run`);
		if (!said.some((line) => / CTA 0 warp 0 /.test(line))) fail(`${what}: no trace of the first block`);
		console.log(`  with the trace and the unwritten check: ${said.length} lines, unwritten ${JSON.stringify(traced.unwritten)}, ${traced.ms.toFixed(0)} ms`);
		if (found > 0) console.log(`  ${races[0]}\n  ${JSON.stringify(answer.launches[0].raceRecords[0])}`);
	}
}

for (const gpu of ['a100-80', 'h100']) {
	const { error } = ask({ run: 'sim', spec: '/kernels/sm_103a/tcgen05_gemm.json', gpu });
	const expected = readFileSync(`${native}/${gpu}-refused.txt`, 'utf8').trim();
	if (error !== expected) fail(`tcgen05_gemm on the ${gpu}: ${error}, natively ${expected}`);
	console.log(`tcgen05_gemm on the ${gpu}: ${error}`);
}

// The perceptron trained by its kernels against the same training in double precision here: the losses agree to what
// TF32's ten bits of an operand leave.
const pixels = file('mnist/images.bin');
const labels = new Int32Array(new Uint8Array(file('kernels/mnist.labels.bin')).buffer);
const weights = (name) => Float64Array.from(new Float32Array(new Uint8Array(file(`kernels/mnist.${name}.bin`)).buffer));
const images = Float32Array.from({ length: 1408 * 256 }, (_, i) => (pixels[i] ?? 0) / 255);
const [TRAIN, TEST] = [1024, 256];

function reference(batch, rate, steps) {
	const [w1, w2] = [weights('w1'), weights('w2')];
	const forward = (row) => {
		const h = Float64Array.from({ length: 64 }, (_, n) => {
			let sum = 0;
			for (let i = 0; i < 256; i += 1) sum += images[row * 256 + i] * w1[n * 256 + i];
			return Math.max(sum, 0);
		});
		const z = Array.from({ length: 10 }, (_, c) => h.reduce((sum, v, n) => sum + v * w2[c * 64 + n], 0));
		const top = Math.max(...z);
		const e = z.map((v) => Math.exp(v - top));
		const total = e.reduce((sum, v) => sum + v, 0);
		return { h, z, top, p: e.map((v) => v / total) };
	};
	const losses = [];
	for (let step = 0; step < steps; step += 1) {
		const [g1, g2] = [new Float64Array(64 * 256), new Float64Array(10 * 64)];
		let loss = 0;
		for (let b = 0; b < batch; b += 1) {
			const row = ((step * batch) % TRAIN) + b;
			const { h, p } = forward(row);
			loss -= Math.log(p[labels[row]]) / batch;
			const dl = p.map((v, c) => (v - (c === labels[row] ? 1 : 0)) / batch);
			for (let n = 0; n < 64; n += 1) {
				let dh = 0;
				for (let c = 0; c < 10; c += 1) {
					g2[c * 64 + n] += dl[c] * h[n];
					dh += dl[c] * w2[c * 64 + n];
				}
				if (h[n] > 0) for (let i = 0; i < 256; i += 1) g1[n * 256 + i] += dh * images[row * 256 + i];
			}
		}
		losses.push(loss);
		g1.forEach((g, i) => (w1[i] -= rate * g));
		g2.forEach((g, i) => (w2[i] -= rate * g));
	}
	let hits = 0;
	for (let row = TRAIN; row < TRAIN + TEST; row += 1) {
		const { z, top } = forward(row);
		hits += z.indexOf(top) === labels[row];
	}
	return { losses, hits };
}

put('/kernels/mnist.x.bin', new Uint8Array(images.buffer));
for (const [gpu, batch, steps] of [['b300', 64, 96], ['b300', 16, 24], ['b300', 128, 48], ['b200', 64, 4], ['h100', 128, 4], ['a100-80', 64, 4]]) {
	const folder = `/kernels/${gpus[gpu]}`;
	const rate = JSON.parse(file(`kernels/${gpus[gpu]}/mnist${batch}.json`)).buffers.find(({ name }) => name === 'now').writes[2].f32;
	const launch = (launches, first, read) => {
		const now = new DataView(new ArrayBuffer(12));
		now.setInt32(0, batch, true);
		now.setInt32(4, first, true);
		now.setFloat32(8, rate, true);
		put(`${folder}/now.bin`, new Uint8Array(now.buffer));
		const answer = ask({ run: 'step', writes: [{ buffer: 'now', file: 'now.bin' }], launches, functional: true, read });
		if (answer.error) throw new Error(`mnist on the ${gpu}: ${answer.error}`);
		return { ms: answer.ms, score: new Float32Array(new Uint8Array(Buffer.from(answer.buffers.score, 'hex')).buffer) };
	};
	const opened = ask({ run: 'open', spec: `${folder}/mnist${batch}.json`, gpu });
	if (opened.error) throw new Error(opened.error);
	const { losses, hits } = reference(batch, rate, steps);
	let ms = 0;
	let worst = 0;
	const got = losses.map((loss, step) => {
		const ran = launch([0, 1, 2, 3, 4], (step * batch) % TRAIN, ['score']);
		ms += ran.ms;
		worst = Math.max(worst, Math.abs(ran.score[0] - loss) / loss);
		return ran.score[0];
	});
	let right = 0;
	for (let first = TRAIN; first < TRAIN + TEST; first += batch) right += launch([0, 1], first, ['score']).score[1];
	console.log(`mnist on the ${gpu}, ${batch} a step at ${rate}: opened in ${opened.ms.toFixed(0)} ms, ${steps} steps, ${(ms / steps).toFixed(0)} ms each; loss ${got[0].toFixed(3)} to ${got.at(-1).toFixed(3)}, within ${(100 * worst).toFixed(2)}% of the reference; ${right} of ${TEST} right, the reference ${hits}`);
	if (!(worst < 0.03) || Math.abs(right - hits) > 6) fail(`mnist on the ${gpu}, ${batch} a step: ${got} against ${losses}`);
}

for (const name of readdirSync(new URL('ptx/', demo))) put(`/ptx/${name}`, file(`ptx/${name}`));
// Each kernel's wait, which the demo takes out with one click (site/src/components/demo/presets.ts).
const waits = {
	shared_sum: ['  bar.sync 0;'],
	copy_wait: ['  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%landed], 0;', '  @!%ready bra wait;'],
	tensor_core: ['  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%finished], 0;', '  @!%ready bra wait;'],
};
for (const [name, lines] of Object.entries(waits)) {
	const source = file(`ptx/${name}.ptx`).toString();
	const expected = file(`ptx/${name}.expected.bin`).toString('hex');
	const request = { run: 'ptx', spec: `/ptx/${name}.json`, schedules: 8, fuel: 200000 };
	const right = ask({ ...request, source });
	if (!right.audit?.ok) fail(`${name}: ${JSON.stringify(right).slice(0, 1000)}`);
	const outputs = [right.roundRobin, ...(right.schedules ?? [])].map((s) => s?.buffers?.out);
	if (!outputs.every((out) => out === expected)) fail(`${name}: outputs ${outputs.map((o) => o === expected)}`);
	console.log(`${name}: audited, ${outputs.length} schedules as expected, ${right.ms.toFixed(0)} ms`);
	let broken = source;
	for (const line of lines) {
		if (!broken.includes(`${line}\n`)) fail(`${name}: no line ${line}`);
		broken = broken.replace(`${line}\n`, `${line.replace('  ', '  // ')}\n`);
	}
	const wrong = ask({ ...request, source: broken });
	if (wrong.audit?.ok !== false) fail(`${name} without its wait: ${JSON.stringify(wrong).slice(0, 1000)}`);
	const off = [wrong.roundRobin, ...(wrong.schedules ?? [])].filter((s) => s?.buffers?.out !== expected).length;
	console.log(`${name} without its wait: ${wrong.audit?.why}; ${off} schedules wrong, ${wrong.ms.toFixed(0)} ms`);
}
const typo = ask({ run: 'ptx', source: file('ptx/shared_sum.ptx').toString().replace('add.u32 %sum', 'add.f16 %sum') });
if (typo.stage !== 'check') fail(`a type error: ${JSON.stringify(typo)}`);
console.log(`a type error: ${JSON.stringify(typo.diags)}`);

console.log(failed === 0 ? 'all as expected' : `${failed} failed`);
process.exit(failed === 0 ? 0 : 1);
