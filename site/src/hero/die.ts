// The landing page's hero: a launch on a B200.
//
// The view hangs over the chip the simulator models, one cell per lane: 148 SMs of
// 128 lanes, in the GPCs the part has (floorplan.ts). A launch sweeps the SMs; each
// runs every lane, then its threads diverge and only the active mask keeps running,
// and the mask is the word. The pointer launches more work under it, reads travel
// to the HBM as sparks, and scrolling away drains the chip, SM by SM.

import {
	FULLSCREEN_VERTEX,
	GLSL_HASH,
	bindTarget,
	bindTexture,
	createContext,
	createFinish,
	createProgram,
	createTarget,
	destroyTarget,
	drawFullscreen,
	fitCanvas,
	prefersReducedMotion,
	runLoop,
	sampling,
	type Finish,
	type Program,
	type Target,
} from './gl';
import { Chip, POINT_FLOATS } from './chip';
import { DIE_HALF_HEIGHT, DIE_WIDTH, GPC, HBM, L2_HALF, LINK_HALF, SM, SMS_PER_GPC, WORD_HOME, WORD_LANES, smAt } from './floorplan';
import { placementFor } from './placement';
import type { Field, Theme } from './hero';

const MAX_RATIO = 1.5;
const TILT = 0.52; // radians the view leans back from straight down
const TURN = -0.075; // radians the chip is turned under it
const TAN = 0.36; // half the height of the view at unit distance
const SMALLEST_LANE = 4.2; // CSS pixels, below which lanes are too small to see
const LARGEST_LANE = 9;
const LAMP = 90; // lanes the light hangs over the chip

const CAMERA = `
uniform vec3 uEye;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec3 uForward;
uniform vec2 uView; // half the width and height of the view at unit distance
`;

const RENDER = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
${CAMERA}
uniform sampler2D uState;
uniform sampler2D uWord;
uniform vec4 uWordBox; // center and half size, in lanes
uniform float uPixel; // lanes a pixel covers at unit distance
uniform float uTime;
uniform float uTraffic;
uniform vec2 uLight;
uniform vec3 uBase;
uniform vec3 uSubstrate;
uniform vec3 uPlate;
uniform vec3 uMetal;
uniform vec3 uSram;
uniform vec3 uLane;
uniform vec3 uHot;
uniform vec3 uBank;
uniform vec3 uRead;
uniform vec4 uShine; // ambient, diffuse, sheen, rainbow
uniform float uOver;
out vec4 outColor;
${GLSL_HASH}

const vec2 SM = vec2(${SM.width}.0, ${SM.height}.0);
const vec2 GPC = vec2(${GPC.columns * SM.width}.0, ${GPC.rows * SM.height}.0);
const float GAP = ${GPC.gap}.0;
const float L2 = ${L2_HALF}.0;
const float LINK = ${LINK_HALF}.0;
const float DIE = ${DIE_WIDTH}.0;
const float EDGE = ${DIE_HALF_HEIGHT}.0;

// What the view meets at a point of the chip.
vec3 albedo;
vec3 light; // what the point gives off
vec2 bevel; // the lean of its surface
vec2 grating; // direction and pitch of its finest lines, which split light into color
float px;

// A raised block: its color over what lies under it, its rim leaning outward.
float block(vec2 p, vec2 size, float corner, vec3 color, vec2 lines) {
	vec2 d = abs(p) - size + corner;
	float sd = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - corner;
	float cover = clamp(0.5 - sd / px, 0.0, 1.0);
	float rim = smoothstep(-0.16 - px, -0.02, sd) * cover;
	albedo = mix(albedo, color, cover);
	grating = mix(grating, lines, cover);
	bevel = mix(bevel * (1.0 - cover), sign(p) * (d.x > d.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), rim);
	return cover;
}

float wires(float x, float pitch) {
	float line = abs(fract(x / pitch) - 0.5) * pitch;
	return mix(clamp(0.5 - (line - pitch * 0.2) / px, 0.0, 1.0), 0.4, smoothstep(0.35, 0.9, px / pitch));
}

float masked(vec2 p) {
	vec2 uv = (p - uWordBox.xy) / uWordBox.zw * 0.5 + 0.5;
	return max(uv.x, max(uv.y, 1.0 - min(uv.x, uv.y))) > 1.0 ? 0.0 : smoothstep(0.32, 0.6, texture(uWord, vec2(uv.x, 1.0 - uv.y)).a);
}

void add(vec3 color, float amount) {
	light = mix(light + color * amount, mix(light, color, min(amount, 1.0)), uOver);
	if (uOver > 0.5) albedo *= 1.0 - min(amount, 1.0);
}

// A moment's issue: bright when a warp issues, fading until the next one does.
float issue(int unit, int stream, float rate) {
	float beat = uTime * rate + hash(ivec3(unit, stream, 1)) * 16.0;
	return step(0.42, hash(ivec3(unit, stream, int(beat)))) * exp(-fract(beat) * 2.2);
}

void sm(vec2 p, vec2 v, int slot) {
	vec4 state = texelFetch(uState, ivec2(slot, 0), 0);
	// An SM the part has fused off sinks into the die.
	float alive = 0.22 + 0.78 * state.z;
	block(v - SM * 0.5, vec2(8.8, 5.85), 0.5, mix(uSubstrate, uPlate, alive), vec2(0.2, 5.0 * state.z));
	// The running lanes warm the silicon between them, so the word reads as one stroke.
	add(uLane, state.y * masked(p) * mix(0.16, 0.34, uOver));
	vec2 cell, f;
	if (v.y < 2.95) {
		// Two rows of sixteen: the 32 banks of shared memory.
		vec2 c = v - vec2(1.0, 0.75);
		if (c.x < 0.0 || c.x > 16.0 || c.y < 0.0 || c.y > 2.0) return;
		cell = floor(c);
		f = c - cell - 0.5;
		float cover = block(f, vec2(0.42, 0.38), 0.05, mix(uSubstrate, uSram, alive), vec2(1.0, 9.0 * state.z));
		int bank = int(cell.y) * 16 + int(cell.x);
		float busy = 0.35 + 0.65 * issue(slot * 64 + bank, 7, 3.0);
		float on = masked(p - f);
		add(mix(uBank, uLane, 0.6 * on * uOver), cover * busy * (state.y * on * 0.95 + state.x * 0.6));
		return;
	}
	// Four partitions of 32 lanes; a warp that issues lights its whole partition.
	vec2 part = vec2(v.x < 9.0 ? 0.0 : 1.0, v.y < 7.4 ? 0.0 : 1.0);
	vec2 c = v - vec2(0.8, 3.2) - part * vec2(8.4, 4.4);
	if (c.x < 0.0 || c.x > 8.0 || c.y < 0.0 || c.y > 4.0) return;
	cell = floor(c);
	f = c - cell - 0.5;
	float cover = block(f, vec2(0.39), 0.1, mix(uSubstrate, uMetal, alive), vec2(0.0, 7.0 * state.z));
	int unit = slot * 4 + int(part.y) * 2 + int(part.x);
	float flash = issue(unit, 3, 5.5);
	float on = masked(p - f);
	float jitter = 0.86 + 0.14 * hash(ivec3(unit, int(cell.y) * 8 + int(cell.x), 2));
	add(uLane, cover * jitter * (state.y * on * mix(0.62 + 0.38 * flash, 0.84 + 0.16 * flash, uOver) + state.x * (0.35 + 0.45 * flash)));
	light += uHot * cover * flash * (state.y * on * 0.35 + state.x * state.x * 0.5) * (1.0 - uOver);
}

void chip(vec2 p) {
	albedo = uSubstrate;
	light = vec3(0.0);
	bevel = vec2(0.0);
	grating = vec2(0.0);
	float ax = abs(p.x);
	if (abs(p.y) > EDGE + 1.2 || ax > LINK + DIE + ${HBM.gap + HBM.width}.0) {
		// The package: vias, and small capacitors around the chip.
		vec2 q = p / 7.0;
		vec2 f = (fract(q) - 0.5) * 7.0;
		float pick = hash(ivec3(ivec2(floor(q)), 4));
		if (pick > 0.86) block(f, vec2(2.3, 1.25), 0.2, uPlate * 1.3, vec2(0.0));
		else block(f, vec2(0.42), 0.42, uSubstrate * 1.7, vec2(0.0));
		return;
	}
	if (ax > LINK + DIE) {
		float out_ = ax - LINK - DIE;
		if (out_ < ${HBM.gap}.0) {
			albedo = mix(uSubstrate, uPlate, 0.5 + 0.5 * wires(p.y, 1.0));
			return;
		}
		// A stack of HBM: channels of banks.
		float stack = floor((p.y + EDGE) / ${HBM.pitch.toFixed(1)});
		vec2 v = vec2(out_ - ${(HBM.gap + HBM.width / 2).toFixed(1)}, p.y + EDGE - (stack + 0.5) * ${HBM.pitch.toFixed(1)});
		block(v, vec2(${(HBM.width / 2 - 0.3).toFixed(1)}, ${(HBM.pitch / 2 - 1.1).toFixed(1)}), 0.8, uPlate, vec2(0.5, 3.0));
		vec2 q = v / vec2(3.6, 1.9);
		vec2 f = (fract(q) - 0.5) * vec2(3.6, 1.9);
		if (abs(v.x) < 14.4 && abs(v.y) < 15.2) {
			float cover = block(f, vec2(1.5, 0.66), 0.08, uSram, vec2(0.5, 6.0));
			int bank = int(floor(q.x) + 64.0) * 256 + int(floor(q.y) + 64.0) + int(stack) * 65536 * int(sign(p.x));
			add(uRead, cover * uTraffic * 0.30 * step(0.86, hash(ivec3(bank, 9, int(uTime * 3.0 + hash(ivec3(bank, 1, 1)) * 8.0)))));
		}
		return;
	}
	if (ax < LINK) {
		// The link between the dies.
		albedo = mix(uSubstrate, uSram, wires(p.y, 0.8));
		grating = vec2(1.0, 4.0);
		float dash = fract(p.x * 0.05 * sign(hash(ivec3(int(floor(p.y / 0.8)), 2, 2)) - 0.5) + uTime * 0.9 + hash(ivec3(int(floor(p.y / 0.8)), 3, 3)));
		add(uBank, uTraffic * 0.35 * wires(p.y, 0.8) * smoothstep(0.75, 1.0, dash));
		return;
	}
	albedo = uSubstrate * 1.15;
	vec2 d = vec2(p.x > 0.0 ? p.x - LINK : p.x + LINK + DIE, p.y);
	float right = step(GPC.x + GAP * 0.5, d.x);
	float across = d.x - right * (GPC.x + GAP);
	if (abs(p.y) < L2) {
		// The L2: 96 slices to a die, either side of the crossbar's spine.
		if (abs(p.y) < 2.0) {
			albedo = mix(uSubstrate, uSram, wires(p.y, 0.7));
			grating = vec2(1.0, 4.0);
			return;
		}
		float slice = d.x / (DIE / 48.0);
		vec2 f = vec2((fract(slice) - 0.5) * DIE / 48.0, abs(p.y) - 4.8);
		float cover = block(f, vec2(1.36, 2.35), 0.12, uSram, vec2(1.0, 11.0));
		int id = int(slice) + (p.y > 0.0 ? 100 : 0) + (p.x > 0.0 ? 200 : 0);
		add(uBank, cover * uTraffic * 0.4 * issue(id, 5, 4.0));
		return;
	}
	if (across < 0.0 || across > GPC.x || abs(p.y) > EDGE) {
		// Wires between the GPCs; where they cross the word they carry the light of the SM to their left.
		float wire = wires(p.x, 0.8) * step(abs(p.y), EDGE);
		albedo = mix(uSubstrate, uSram, wire);
		int row = clamp(int((abs(p.y) - L2) / SM.y), 0, ${GPC.rows - 1});
		int left = p.y < 0.0 ? (p.x > 0.0 ? 2 : 0) : (p.x > 0.0 ? 5 : 7);
		int beside = left * ${SMS_PER_GPC} + (p.y < 0.0 ? ${GPC.rows - 1} - row : row) * ${GPC.columns} + ${GPC.columns - 1};
		add(uLane, 0.42 * wire * masked(p) * texelFetch(uState, ivec2(beside, 0), 0).y);
		return;
	}
	int k = (p.x > 0.0 ? 2 : 0) + int(right);
	int gpc = p.y < 0.0 ? k : 7 - k;
	vec2 l = vec2(across, p.y < 0.0 ? p.y + EDGE : p.y - L2);
	ivec2 at = ivec2(l / SM);
	sm(p, l - vec2(at) * SM, gpc * ${SMS_PER_GPC} + at.y * ${GPC.columns} + at.x);
}

void main() {
	vec2 ndc = vUv * 2.0 - 1.0;
	vec3 ray = uForward + uRight * ndc.x * uView.x + uUp * ndc.y * uView.y;
	float reach = uEye.z / -ray.z;
	vec2 p = uEye.xy + ray.xy * reach;
	px = uPixel * reach * 1.15;
	chip(p);

	vec3 at = vec3(p, 0.0);
	vec3 toEye = normalize(uEye - at);
	vec3 toLight = normalize(vec3(uLight, ${LAMP}.0) - at);
	vec3 halfway = normalize(toEye + toLight);
	vec3 n = normalize(vec3(bevel * 0.7, 1.0));
	vec3 col = albedo * (uShine.x + uShine.y * max(dot(n, toLight), 0.0));
	float sheen = pow(max(dot(n, halfway), 0.0), 18.0);
	col += uShine.z * sheen * (0.25 + 0.75 * albedo);
	// Lines as fine as a wavelength split the sheen into colors that slide as the light or the view moves.
	float phase = dot(halfway.xy, vec2(grating.x, 1.0 - grating.x)) * grating.y + grating.x * 0.35;
	vec3 rainbow = cos(6.2831853 * (phase + vec3(0.0, 0.33, 0.67)));
	col += uShine.w * min(grating.y, 1.0) * (0.35 + 0.65 * sheen) * mix(0.5 + 0.5 * rainbow, 0.5 * rainbow, uOver);
	col += light;
	// The far side of the chip sinks into the dark.
	float far = smoothstep(1.15, 2.1, reach * length(ray) / length(uEye));
	outColor = vec4(mix(col, uBase, far), 1.0);
}`;

const READ_VERTEX = `#version 300 es
layout(location = 0) in vec3 aPoint;
${CAMERA}
uniform float uSize; // pixels one lane covers at unit distance
out float vBright;
void main() {
	vec3 rel = vec3(aPoint.xy, 0.4) - uEye;
	float depth = dot(rel, uForward);
	vBright = aPoint.z;
	gl_Position = vec4(dot(rel, uRight) / uView.x, dot(rel, uUp) / uView.y, 0.0, depth);
	gl_PointSize = aPoint.z > 0.0 ? 3.4 * uSize / depth * (0.55 + 0.45 * aPoint.z) : 0.0;
}`;

const READ_FRAGMENT = `#version 300 es
precision highp float;
in float vBright;
uniform vec3 uRead;
uniform float uOver;
out vec4 outColor;
void main() {
	vec2 d = gl_PointCoord * 2.0 - 1.0;
	float a = vBright * exp(-dot(d, d) * 5.0);
	outColor = vec4(uRead * a, a * uOver);
}`;

type Color = [number, number, number];
type Vector = [number, number, number];

interface Palette {
	/** The dark past the chip, the package, the plates blocks sit on, the logic and the memories. */
	base: Color;
	substrate: Color;
	plate: Color;
	metal: Color;
	sram: Color;
	/** Light: a running lane, a warp's issue, a bank of shared memory, a read. */
	lane: Color;
	hot: Color;
	bank: Color;
	read: Color;
	/** Ambient light, diffuse light, sheen, and how strongly fine lines split it into color. */
	shine: [number, number, number, number];
	/** 0 where lit cells add light to the chip, 1 where they are painted over a bright one. */
	over: 0 | 1;
	finish: Finish;
}

const PALETTES: Record<Theme, Palette> = {
	dark: {
		base: [0.02, 0.045, 0.036],
		substrate: [0.013, 0.034, 0.027],
		plate: [0.034, 0.072, 0.062],
		metal: [0.088, 0.16, 0.14],
		sram: [0.075, 0.12, 0.15],
		lane: [0.07, 0.95, 0.58],
		hot: [0.6, 0.8, 0.6],
		bank: [0.05, 0.68, 0.72],
		read: [1.7, 0.86, 0.22],
		shine: [0.6, 0.85, 0.26, 0.2],
		over: 0,
		finish: { threshold: 0.45, glow: [0.6, 0.75], vignette: 0.45, knee: 0.8 },
	},
	light: {
		base: [0.98, 0.99, 0.983],
		substrate: [0.925, 0.965, 0.945],
		plate: [0.875, 0.93, 0.905],
		metal: [0.77, 0.86, 0.82],
		sram: [0.76, 0.84, 0.89],
		lane: [0.02, 0.58, 0.39],
		hot: [0, 0, 0],
		bank: [0.06, 0.52, 0.62],
		read: [0.93, 0.5, 0.08],
		shine: [0.86, 0.2, 0.05, 0.17],
		over: 1,
		finish: { threshold: 1.2, glow: [0.1, 0.1], vignette: 0.06, knee: 1 },
	},
};

interface View {
	eye: Vector;
	right: Vector;
	up: Vector;
	forward: Vector;
}

/** A view of `target` on the chip from `distance`, leaning back by `tilt` and turned by `turn`. */
function viewOf(target: [number, number], distance: number, tilt: number, turn: number): View {
	const [c, s] = [Math.cos(turn), Math.sin(turn)];
	const turned = (x: number, y: number, z: number): Vector => [c * x - s * y, s * x + c * y, z];
	const forward = turned(0, Math.sin(tilt), -Math.cos(tilt));
	return {
		eye: [target[0] - forward[0] * distance, target[1] - forward[1] * distance, -forward[2] * distance],
		right: turned(1, 0, 0),
		up: turned(0, Math.cos(tilt), Math.sin(tilt)),
		forward,
	};
}

/** The direction from the eye through a point of the screen, one unit deep. */
function rayThrough(view: View, x: number, y: number, halfWidth: number): Vector {
	return [0, 1, 2].map((i) => view.forward[i] + view.right[i] * x * halfWidth + view.up[i] * y * TAN) as Vector;
}

/**
 * Run the chip on `canvas`, filling `hero`, with `gpcSMs` SMs enabled in each GPC
 * and the active mask spelling `text` in the CSS font `family`, which must have
 * loaded. Returns null when the browser has no GPU to draw it.
 */
export function startDie(hero: HTMLElement, canvas: HTMLCanvasElement, text: string, family: string, theme: Theme, gpcSMs: number[]): Field | null {
	const gl = createContext(canvas);
	if (!gl) return null;
	const reduced = prefersReducedMotion();
	let palette = PALETTES[theme];

	const vao = gl.createVertexArray()!;
	const render = createProgram(gl, FULLSCREEN_VERTEX, RENDER);
	const reads = createProgram(gl, READ_VERTEX, READ_FRAGMENT);
	const finish = createFinish(gl, vao);
	const chip = new Chip(gpcSMs, (Math.random() * 2 ** 31) >>> 0);
	if (reduced) chip.settle();

	const state = gl.createTexture()!;
	gl.bindTexture(gl.TEXTURE_2D, state);
	gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, chip.state.length / 4, 1);
	sampling(gl, gl.NEAREST);
	const word = gl.createTexture()!;
	const points = gl.createVertexArray()!;
	const pointBuffer = gl.createBuffer()!;
	gl.bindVertexArray(points);
	gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
	gl.bufferData(gl.ARRAY_BUFFER, chip.points.byteLength, gl.DYNAMIC_DRAW);
	gl.enableVertexAttribArray(0);
	gl.vertexAttribPointer(0, POINT_FLOATS, gl.FLOAT, false, 0, 0);

	let pane: [number, number] = [0, 0];
	let image: Target | null = null;
	let target: [number, number] = [0, 0];
	let distance = 1;
	let wordBox = [0, 0, 1, 1];

	/** Hang the view so the word, in lanes, lands where the layout leaves room for it. */
	const build = () => {
		const w = Math.max(1, canvas.clientWidth);
		const h = Math.max(1, canvas.clientHeight);
		if (w === pane[0] && h === pane[1]) return;
		pane = [w, h];
		fitCanvas(canvas, MAX_RATIO);
		if (image) destroyTarget(gl, image);
		image = createTarget(gl, canvas.width, canvas.height);

		const mask = document.createElement('canvas');
		const ctx = mask.getContext('2d')!;
		const font = `680 200px ${family}`;
		ctx.font = font;
		const ink = ctx.measureText(text);
		mask.width = Math.ceil(ink.actualBoundingBoxLeft + ink.actualBoundingBoxRight);
		mask.height = Math.ceil(ink.actualBoundingBoxAscent + ink.actualBoundingBoxDescent);
		ctx.font = font;
		ctx.fillText(text, ink.actualBoundingBoxLeft, ink.actualBoundingBoxAscent);
		gl.bindTexture(gl.TEXTURE_2D, word);
		gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, mask);
		gl.generateMipmap(gl.TEXTURE_2D);
		sampling(gl, gl.LINEAR);
		gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);

		const aspect = mask.height / mask.width;
		const place = placementFor(hero, aspect);
		const lane = Math.min(LARGEST_LANE, Math.max(SMALLEST_LANE, place.width / WORD_LANES));
		const half = place.width / lane / 2;
		wordBox = [...WORD_HOME, half, (half * aspect * 1.08) / Math.cos(TILT)];
		// The word's depth gives its lanes their size on screen; its place on screen then fixes the eye.
		const depth = h / (2 * TAN * lane);
		const level = viewOf([0, 0], 1, TILT, TURN);
		const ray = rayThrough(level, (2 * place.cx) / w - 1, 1 - (2 * place.cy) / h, (TAN * w) / h);
		distance = (depth * -ray[2]) / Math.cos(TILT);
		target = [
			WORD_HOME[0] + level.forward[0] * distance - ray[0] * depth,
			WORD_HOME[1] + level.forward[1] * distance - ray[1] * depth,
		];
	};

	let view = viewOf(target, distance, TILT, TURN);
	let pointer: [number, number] | null = null;
	const lean: [number, number] = [0, 0];
	/** The point of the chip under a point of the screen. */
	const under = (x: number, y: number): [number, number] => {
		const ray = rayThrough(view, x, y, (TAN * pane[0]) / pane[1]);
		const reach = view.eye[2] / -ray[2];
		return [view.eye[0] + ray[0] * reach, view.eye[1] + ray[1] * reach];
	};
	if (!reduced) {
		let launched = -1;
		hero.addEventListener('pointermove', (event) => {
			const rect = canvas.getBoundingClientRect();
			pointer = [(2 * (event.clientX - rect.left)) / rect.width - 1, 1 - (2 * (event.clientY - rect.top)) / rect.height];
			// Each SM the pointer enters starts a launch around it.
			const at = under(...pointer);
			const sm = smAt(...at);
			if (sm !== launched && sm >= 0) chip.launch(...at, 30, 0.9);
			launched = sm;
		}, { passive: true });
		hero.addEventListener('pointerdown', (event) => {
			if (pointer && !(event.target as Element).closest('a, button, code')) chip.launch(...under(...pointer), 170, 1);
		});
		hero.addEventListener('pointerleave', () => (pointer = null));
	}

	const useCamera = (program: Program) => {
		gl.uniform3fv(program.uniform('uEye'), view.eye);
		gl.uniform3fv(program.uniform('uRight'), view.right);
		gl.uniform3fv(program.uniform('uUp'), view.up);
		gl.uniform3fv(program.uniform('uForward'), view.forward);
		gl.uniform2f(program.uniform('uView'), (TAN * pane[0]) / pane[1], TAN);
		gl.uniform1f(program.uniform('uOver'), palette.over);
		gl.uniform3fv(program.uniform('uRead'), palette.read);
	};

	const frame = (seconds: number, dt: number) => {
		if (!image) return;
		const box = hero.getBoundingClientRect();
		chip.advance(dt, Math.min(1, Math.max(0, -box.top / (0.75 * box.height))));

		// The view drifts, and leans a little toward the pointer.
		const ease = 1 - Math.exp(-dt * 2.2);
		const goal = pointer ?? [0, 0];
		lean[0] += (goal[0] - lean[0]) * ease;
		lean[1] += (goal[1] - lean[1]) * ease;
		const drift = reduced ? 0 : 1;
		view = viewOf(
			target,
			distance,
			TILT + 0.03 * lean[1] + 0.008 * drift * Math.sin(seconds * 0.17),
			TURN + 0.045 * lean[0] + 0.012 * drift * Math.sin(seconds * 0.11),
		);

		gl.bindTexture(gl.TEXTURE_2D, state);
		gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, chip.state.length / 4, 1, gl.RGBA, gl.FLOAT, chip.state);
		gl.useProgram(render.program);
		useCamera(render);
		bindTexture(gl, 0, state, render.uniform('uState'));
		bindTexture(gl, 1, word, render.uniform('uWord'));
		gl.uniform4fv(render.uniform('uWordBox'), wordBox);
		gl.uniform1f(render.uniform('uPixel'), (2 * TAN) / image.height);
		gl.uniform1f(render.uniform('uTime'), seconds % 3600);
		gl.uniform1f(render.uniform('uTraffic'), chip.traffic);
		// The light hangs where the chip mirrors it at `glare`, which follows the pointer and drifts.
		const glare = under(0.2 + 0.6 * lean[0] + 0.3 * drift * Math.sin(seconds * 0.09), 0.2 + 0.6 * lean[1]);
		const past = 1 + LAMP / view.eye[2];
		gl.uniform2f(render.uniform('uLight'), view.eye[0] + (glare[0] - view.eye[0]) * past, view.eye[1] + (glare[1] - view.eye[1]) * past);
		gl.uniform3fv(render.uniform('uBase'), palette.base);
		gl.uniform3fv(render.uniform('uSubstrate'), palette.substrate);
		gl.uniform3fv(render.uniform('uPlate'), palette.plate);
		gl.uniform3fv(render.uniform('uMetal'), palette.metal);
		gl.uniform3fv(render.uniform('uSram'), palette.sram);
		gl.uniform3fv(render.uniform('uLane'), palette.lane);
		gl.uniform3fv(render.uniform('uHot'), palette.hot);
		gl.uniform3fv(render.uniform('uBank'), palette.bank);
		gl.uniform4fv(render.uniform('uShine'), palette.shine);
		drawFullscreen(gl, vao, image);

		gl.bindVertexArray(points);
		gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
		gl.bufferSubData(gl.ARRAY_BUFFER, 0, chip.points);
		gl.useProgram(reads.program);
		useCamera(reads);
		gl.uniform1f(reads.uniform('uSize'), image.height / (2 * TAN));
		gl.enable(gl.BLEND);
		gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
		bindTarget(gl, image);
		gl.drawArrays(gl.POINTS, 0, chip.points.length / POINT_FLOATS);
		gl.disable(gl.BLEND);

		finish(image, palette.finish);
	};

	const settle = () => {
		build();
		if (reduced) frame(0, 0);
	};
	let resizing = 0;
	addEventListener('resize', () => {
		clearTimeout(resizing);
		resizing = window.setTimeout(settle, 150);
	});
	settle();
	if (!reduced) runLoop(canvas, frame);
	return {
		setTheme(next) {
			palette = PALETTES[next];
			if (reduced) frame(0, 0);
		},
	};
}
