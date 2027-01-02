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

let said = [];
const { default: load } = await import(new URL(`nvgpu${bits}.mjs`, demo));
let began = performance.now();
const module = await load({
	wasmBinary: gunzipSync(file(`nvgpu${bits}.wasm.gz`)),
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

const index = JSON.parse(file('kernels/index.json'));
for (const entry of readdirSync(new URL('kernels/', demo), { recursive: true, withFileTypes: true })) {
	if (!entry.isFile()) continue;
	const path = `${entry.parentPath}/${entry.name}`.slice(new URL('kernels/', demo).pathname.length).replace(/^\//, '');
	put(`/kernels/${path}`, file(`kernels/${path}`));
}

for (const [name, { targets }] of Object.entries(index)) {
	for (const [gpu, target] of Object.entries(gpus)) {
		if (!targets.includes(target)) continue;
		const what = `${name} on the ${gpu}`;
		const spec = `/kernels/${target}/${name}.json`;
		const answer = ask({ run: 'sim', spec, gpu, races: true });
		if (answer.error) {
			fail(`${what}: ${answer.error}`);
			continue;
		}
		const expected = readFileSync(`${native}/${gpu}-${name}.txt`, 'utf8');
		const [launch] = answer.launches;
		if (!expected.startsWith(launch.report)) fail(`${what}: not the native report\n${launch.report}\n${expected}`);
		for (const race of launch.races) if (!expected.includes(race)) fail(`${what}: the native run has no race ${race}`);
		const races = expected.split('\n').filter((line) => line.startsWith('  race ')).length;
		if (races !== launch.races.length) fail(`${what}: ${launch.races.length} races, the native run ${races}`);
		if (name.endsWith('_race') !== races > 0) fail(`${what}: ${races} races`);
		if (name !== 'rotate_race' && answer.mismatches.length > 0) fail(`${what}: ${answer.mismatches}`);
		if (name === 'rotate_race' && answer.mismatches.length === 0) fail(`${what}: the picture came out right`);
		const { counters } = launch;
		console.log(`${what}: ${counters.cycles} active cycles, ${counters.instExecuted} instructions, ${races} races, ${answer.ms.toFixed(0)} ms`);
		if (gpu !== (targets.includes('sm_103a') ? 'b300' : 'b200')) continue;
		const traced = ask({ run: 'sim', spec, gpu, races: true, unwritten: true, trace: true });
		if (traced.launches[0].report !== launch.report) fail(`${what}: the trace changes the run`);
		console.log(`  with the trace and the unwritten check: ${said.length} lines, unwritten ${JSON.stringify(traced.unwritten)}, ${traced.ms.toFixed(0)} ms`);
		if (races > 0) console.log(`  ${launch.races[0]}\n  ${JSON.stringify(launch.raceRecords[0])}`);
	}
}

for (const gpu of ['a100-80', 'h100']) {
	const { error } = ask({ run: 'sim', spec: '/kernels/sm_103a/tcgen05_gemm.json', gpu });
	const expected = readFileSync(`${native}/${gpu}-refused.txt`, 'utf8').trim();
	if (error !== expected) fail(`tcgen05_gemm on the ${gpu}: ${error}, natively ${expected}`);
	console.log(`tcgen05_gemm on the ${gpu}: ${error}`);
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
const typo = ask({ run: 'ptx', source: file('ptx/shared_sum.ptx').toString().replace('add.u32 %sum', 'add.f32 %sum') });
if (typo.stage !== 'check') fail(`a type error: ${JSON.stringify(typo)}`);
console.log(`a type error: ${JSON.stringify(typo.diags)}`);

console.log(failed === 0 ? 'all as expected' : `${failed} failed`);
process.exit(failed === 0 ? 0 : 1);
