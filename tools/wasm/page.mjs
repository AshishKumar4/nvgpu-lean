// The demo page in real browsers: the built site served as it is deployed, every section run, and what it says checked.
// Usage: node tools/wasm/page.mjs DIST SHOTS BROWSER...   (chromium, firefox, webkit; `playwright` installed beside)
import { createServer } from 'node:http';
import { mkdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { extname, join, resolve } from 'node:path';

const [dist, shots, ...browsers] = process.argv.slice(2);
const playwright = createRequire(join(process.cwd(), 'x.js'))('playwright');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
	'.svg': 'image/svg+xml', '.webp': 'image/webp', '.woff2': 'font/woff2', '.gz': 'application/gzip' };
const server = createServer((request, response) => {
	const path = decodeURIComponent(new URL(request.url, 'http://x').pathname);
	try {
		const file = join(resolve(dist), path.endsWith('/') ? `${path}index.html` : path);
		const body = readFileSync(file);
		response.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream', 'content-length': body.length });
		response.end(body);
	} catch {
		response.writeHead(404).end();
	}
});
await new Promise((listening) => server.listen(0, '127.0.0.1', listening));
const site = `http://127.0.0.1:${server.address().port}`;
mkdirSync(shots, { recursive: true });

const check = (holds, what) => {
	if (!holds) throw new Error(what);
	console.log(`  ok ${what}`);
};

for (const name of browsers) {
	const browser = await playwright[name].launch();
	console.log(`${name} ${browser.version()}`);
	for (const look of name === 'chromium'
		? [{ colorScheme: 'dark', width: 1440 }, { colorScheme: 'light', width: 1440 }, { colorScheme: 'dark', width: 390, bits: 32 }]
		: [{ colorScheme: 'dark', width: 1440 }]) {
		const page = await browser.newPage({ colorScheme: look.colorScheme, viewport: { width: look.width, height: 900 } });
		// A browser without 64-bit memory: the page asks with a module that has one (engine.ts).
		if (look.bits === 32) await page.addInitScript(() => { WebAssembly.validate = () => false; });
		const loaded = [];
		page.on('request', (request) => request.url().includes('/demo/nvgpu') && loaded.push(request.url()));
		// Once what was dimmed for the run has come back.
		const shot = async (part) => await page.waitForTimeout(400) || page.screenshot({ path: join(shots, `${name}-${look.colorScheme}-${look.width}-${part}.png`), fullPage: false });
		const wrong = [];
		page.on('pageerror', (error) => wrong.push(String(error)));
		page.on('console', (message) => message.type() === 'error' && wrong.push(message.text()));
		page.on('response', (response) => response.status() >= 400 && wrong.push(`${response.status()} ${response.url()}`));
		const text = (selector) => page.locator(selector).innerText();
		const settled = (selector, pattern) => page.waitForFunction(
			([at, wanted]) => new RegExp(wanted).test(document.querySelector(at)?.innerText ?? ''), [selector, pattern.source], { timeout: 180_000 });
		try {
			let began = Date.now();
			await page.goto(`${site}/`);
			await page.waitForTimeout(1500);
			check(loaded.length === 0, 'the landing page loads no simulator before its demo is near');
			await page.locator('#live-demo').evaluate((section) => section.scrollIntoView());
			await settled('#picture [data-part=verdict]', /every pixel right/);
			console.log(`  loaded and ran the picture in ${Date.now() - began} ms; ${(await text('#picture [data-part=stats]')).replace(/\n/g, ' ')}`);
			check(loaded.every((url) => url.includes(`nvgpu${look.bits ?? 64}.`)), `the ${look.bits ?? 64}-bit module`);
			check(!(await page.evaluate(() => crossOriginIsolated)), 'no cross-origin isolation');
			check((await text('#picture [data-part=wrong-count]')) === '0 of 16,384', 'every pixel right');
			await shot('picture');
			began = Date.now();
			await page.click('#picture [data-part=toggle]');
			await page.waitForSelector('#picture [data-part=caught]:not([hidden])', { timeout: 180_000 });
			console.log(`  ran the race in ${Date.now() - began} ms; ${await text('#picture [data-part=caught]')}`);
			check(/^Warp \d+ .*shared memory at 0x/.test(await text('#picture .demo-what-happened')), 'the race in words');
			check(!(await text('#picture [data-part=wrong-count]')).startsWith('0 '), `wrong pixels: ${await text('#picture [data-part=wrong-count]')}`);
			await shot('race');
			await page.click('#picture [data-part=compare]');
			await page.waitForSelector('#picture [data-part=compare]:not([disabled])', { timeout: 180_000 });
			const bars = await page.locator('#picture [data-part=bars] li b').allInnerTexts();
			check(bars.length === 4 && bars.every((bar) => /µs, [\d,]+ cycles/.test(bar)), `four GPUs: ${bars.join('; ')}`);
			await page.locator('#picture .demo-compare').scrollIntoViewIfNeeded();
			await shot('compare');

			await page.goto(`${site}/demo/#train`);
			await settled('#train [data-part=status]', /Ready/);
			console.log(`  timed a training step: ${(await text('#train .demo-step .demo-stats')).replace(/\n/g, ' ')}; ${(await text('#train [data-part=kernels]')).replace(/\n/g, ' ')}`);
			await shot('train-timed');
			await page.locator('#train [data-part=pad]').scrollIntoViewIfNeeded();
			const pad = await page.locator('#train [data-part=pad]').boundingBox();
			await page.mouse.move(pad.x + pad.width * 0.55, pad.y + pad.height * 0.15);
			await page.mouse.down();
			await page.mouse.move(pad.x + pad.width * 0.5, pad.y + pad.height * 0.85, { steps: 12 });
			await page.mouse.up();
			await page.click('#train [data-part=go]');
			began = Date.now();
			await page.waitForFunction(() => Number(document.querySelector('#train [data-part=step]').innerText) >= 49, undefined, { timeout: 300_000 });
			await page.click('#train [data-part=go]');
			await settled('#train [data-part=go]', /Train/);
			console.log(`  48 steps in ${Date.now() - began} ms: loss ${await text('#train [data-part=loss]')}, ${await text('#train [data-part=accuracy]')} right; ${await text('#train [data-part=status]')}`);
			check(Number.parseInt(await text('#train [data-part=accuracy]'), 10) >= 70, 'the network learned');
			await settled('#train [data-part=guess]', /It reads 1/);
			check(true, `a drawn one: ${await text('#train [data-part=guess]')}`);
			await page.locator('#train').scrollIntoViewIfNeeded();
			await shot('train');

			await page.click('#tensor-tab');
			for (const tab of await page.locator('#tensor [data-part=tabs] button').all()) {
				await tab.click();
				await page.waitForFunction(() => document.querySelector('#tensor').classList.contains('is-running'));
				await page.waitForFunction(() => !document.querySelector('#tensor').classList.contains('is-running'), undefined, { timeout: 180_000 });
				const id = await tab.getAttribute('data-value');
				check((await text('#tensor [data-part=exact]')).startsWith('All '), `${id}: ${await text('#tensor [data-part=exact]')}`);
				console.log(`  ${(await text('#tensor [data-part=stats]')).replace(/\n/g, ' ')}`);
				check((await page.isVisible('#tensor [data-part=caught]')) === (id === 'restage'), `${id}: the race shown where there is one`);
				await page.locator('#tensor').evaluate((section) => section.scrollIntoView());
				await shot(`tensor-${id}`);
			}
			await page.click('#tensor [data-part=tabs] button[data-value=kinds]');
			await page.click('#tensor [data-part=gpus] button[data-value=b300]');
			await settled('#tensor [data-part=refused]', /i8/);
			check(true, `INT8 on the B300: ${await text('#tensor [data-part=refused] code')}`);
			await page.click('#tensor [data-part=tabs] button');
			await page.click('#tensor [data-part=gpus] button[data-value=h100]');
			await page.waitForSelector('#tensor [data-part=refused]:not([hidden])', { timeout: 180_000 });
			check((await text('#tensor [data-part=refused]')).startsWith('The H100 refuses'), `H100: ${await text('#tensor [data-part=refused] code')}`);
			await shot('refused');

			await page.click('#editor-tab');
			for (const tab of await page.locator('#editor [data-part=tabs] button').all()) {
				await tab.click();
				await settled('#editor [data-part=verdict]', /No race/);
				began = Date.now();
				await page.click('#editor [data-part=bug]');
				await settled('#editor [data-part=verdict]', /Race caught/);
				console.log(`  ${await tab.innerText()}: ${(await text('#editor [data-part=verdict]')).replace(/\n/g, ' ')} (${Date.now() - began} ms)`);
				await page.locator('#editor').evaluate((section) => section.scrollIntoView());
				await shot(`editor-${await tab.getAttribute('data-value')}`);
				await page.click('#editor [data-part=bug]');
				await settled('#editor [data-part=verdict]', /No race/);
			}
			await page.locator('#editor [data-part=source]').evaluate((area) => {
				area.value = area.value.replace('add.u32', 'add.f16');
				area.dispatchEvent(new Event('input'));
			});
			await settled('#editor [data-part=verdict]', /Type error/);
			check(true, `a type error: ${(await text('#editor [data-part=verdict]')).replace(/\n/g, ' ')}`);
			const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
			check(wide <= 0, `nothing wider than the page (${wide})`);
			check(wrong.length === 0, `no errors on the page ${wrong.join('; ')}`);
		} catch (error) {
			await shot('failed');
			console.log(`FAIL ${name} ${look.colorScheme} ${look.width}: ${error.message}\n${wrong.join('\n')}`);
			process.exitCode = 1;
		}
		await page.close();
	}
	await browser.close();
}
server.close();
