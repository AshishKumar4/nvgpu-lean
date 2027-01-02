// Temporary: a profile of the 64-bit module. node tools/wasm/prof.mjs WHAT OUT
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { Session } from 'node:inspector/promises';
const [what, out] = process.argv.slice(2);
const demo = new URL('../../site/public/demo/', import.meta.url);
const file = (path) => readFileSync(new URL(path, demo));
const { default: load } = await import(new URL('nvgpu64.mjs', demo));
const module = await load({ print() {}, printErr() {}, instantiateWasm(imports, done) {
	WebAssembly.instantiate(gunzipSync(file('nvgpu64.wasm.gz')), imports).then(({ instance, module: m }) => done(instance, m));
	return {};
} });
module.ccall('nvgpu_start', 'number', [], []);
const ask = (request) => JSON.parse(module.ccall('nvgpu_answer', 'string', ['string'], [JSON.stringify(request)]));
for (const entry of readdirSync(new URL('kernels/', demo), { recursive: true, withFileTypes: true })) {
	if (!entry.isFile()) continue;
	const path = `${entry.parentPath}/${entry.name}`.slice(new URL('kernels/', demo).pathname.length).replace(/^\//, '');
	module.FS.mkdirTree(`/kernels/${path}`.replace(/\/[^/]*$/, ''));
	module.FS.writeFile(`/kernels/${path}`, file(`kernels/${path}`));
}
const pixels = file('mnist/images.bin');
module.FS.writeFile('/kernels/mnist.x.bin', new Uint8Array(Float32Array.from({ length: 1408 * 256 }, (_, i) => (pixels[i] ?? 0) / 255).buffer));
const runs = {
	rotate: () => ask({ run: 'sim', spec: '/kernels/sm_103a/rotate.json', gpu: 'b300', races: true }),
	mx: () => ask({ run: 'sim', spec: '/kernels/sm_103a/tc5mx.json', gpu: 'b300' }),
	plain: () => ask({ run: 'sim', spec: '/kernels/sm_103a/rotate.json', gpu: 'b300' }),
	mnist: () => ask({ run: 'step', launches: [0, 1, 2, 3, 4], functional: true, read: ['score'] }),
};
if (what === 'mnist') ask({ run: 'open', spec: '/kernels/sm_103a/mnist64.json', gpu: 'b300' });
for (let i = 0; i < 4; i += 1) {
	const t = performance.now();
	runs[what]();
	console.log(`PROF ${what} ${i}: ${(performance.now() - t).toFixed(0)} ms`);
}
const session = new Session();
session.connect();
await session.post('Profiler.enable');
await session.post('Profiler.start');
for (let i = 0; i < 6; i += 1) runs[what]();
const { profile } = await session.post('Profiler.stop');
writeFileSync(out, JSON.stringify(profile));
process.exit(0);
