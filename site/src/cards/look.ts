// How the cards draw: the hero's silicon, seen over a board that leans back from the
// eye, with blocks that stand on it and light where something runs.

import { GLSL_HASH, type Program } from '../hero/gl';
import type { Theme } from '../hero/hero';
import { PALETTES, type Color, type Palette } from '../hero/palette';
import { GLSL_SILICON, setSilicon } from '../hero/silicon';

/** The width, in CSS pixels, a scene is drawn for. */
export const WIDTH = 560;

export interface Look {
	palette: Palette;
	/** The light of a race. */
	alarm: Color;
}

export const LOOKS: Record<Theme, Look> = {
	dark: { palette: PALETTES.dark, alarm: [1.5, 0.24, 0.34] },
	light: { palette: PALETTES.light, alarm: [0.86, 0.12, 0.26] },
};

/** Set what a scene reads, on the program in use. */
export function setLook(gl: WebGL2RenderingContext, program: Program, { palette, alarm }: Look, seconds: number): void {
	setSilicon(gl, program, palette, seconds);
	gl.uniform3fv(program.uniform('uAlarm'), alarm);
}

/** The shader of a card: `body` defines `scene(p)`, which draws around `p`, the point of the board this pixel looks at. */
export function onBoard(body: string): string {
	return `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
uniform vec2 uHalf; // half the card's width and height, in the scene's units
uniform float uPixel; // the units a pixel covers at the board's middle
uniform vec3 uPointer; // where the pointer is, and how near
uniform vec3 uAlarm;
out vec4 outColor;
${GLSL_HASH}
${GLSL_SILICON}

const float DISTANCE = 430.0; // from the eye to the board's middle
vec2 ground; // the point of the board this pixel looks at
vec2 rise; // how far that point moves for each unit up

// The point this pixel looks at, height over the board.
vec2 over(float height) {
	return ground + rise * height;
}

float bump(float x, float width) {
	return exp(-x * x / (width * width));
}

float shown(float sd) {
	return clamp(0.5 - sd / px, 0.0, 1.0);
}

float edge(vec2 p, vec2 size, float corner) {
	vec2 d = abs(p) - size + corner;
	return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - corner;
}

// What a block hides: its shadow on the board, then its walls, \`wall\` away from this pixel.
void stand(float shade, float low, float wall, vec3 color) {
	albedo *= 1.0 - mix(0.6, 0.17, uOver) * exp(-max(shade, 0.0) / (3.0 + 0.3 * low));
	float cover = shown(wall);
	albedo = mix(albedo, color * mix(0.4, 0.8, uOver), cover);
	light *= 1.0 - cover;
	grating *= 1.0 - cover;
	bevel *= 1.0 - cover;
}

// A block from \`low\` to \`high\` over the board. Gives how much of its top this pixel shows.
float slab(vec2 center, vec2 size, float corner, float low, float high, vec3 color, vec2 lines) {
	// Past the reach of its walls and its shadow there is nothing to draw.
	if (edge(over(0.0) - center, size, corner) > 24.0 + 2.5 * high) return 0.0;
	float wall = 1e3;
	for (int k = 0; k <= 5; k++) wall = min(wall, edge(over(mix(low, high, float(k) / 5.0)) - center, size, corner));
	stand(edge(over(0.0) - center - vec2(0.3, -0.25) * high, size, corner), low, wall, color);
	return block(over(high) - center, size, corner, color, lines);
}

// A curve on the board from a to b, leaving and arriving along x: how far along it p is, and how far from it.
vec2 wire(vec2 p, vec2 a, vec2 b) {
	float run = b.x - a.x;
	float s = clamp((p.x - a.x) / run, 0.0, 1.0);
	float off = p.y - mix(a.y, b.y, s * s * (3.0 - 2.0 * s));
	float slope = (b.y - a.y) * 6.0 * s * (1.0 - s) / run;
	return vec2(s, length(vec2(off / sqrt(1.0 + slope * slope), max(max(a.x - p.x, p.x - b.x), 0.0))));
}

${body}
void main() {
	vec2 screen = (vUv * 2.0 - 1.0) * uHalf * 1.1 + vec2(0.0, 7.0);
	vec2 lean = uPointer.xy / uHalf * uPointer.z;
	float tilt = 0.58 + 0.08 * lean.y;
	float turn = -0.07 + 0.11 * lean.x + 0.012 * sin(uTime * 0.21);
	vec3 eye = DISTANCE * vec3(0.0, -sin(tilt), cos(tilt));
	vec3 ray = vec3(screen.x, screen.y * cos(tilt) + DISTANCE * sin(tilt), screen.y * sin(tilt) - DISTANCE * cos(tilt));
	mat2 turned = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
	float reach = eye.z / -ray.z;
	vec3 spot = vec3(eye.xy + ray.xy * reach, 0.0);
	ground = turned * spot.xy;
	rise = turned * (ray.xy / ray.z);
	px = uPixel * reach * 1.2;

	// The board: vias, and traces between some of them.
	vec2 p = ground;
	albedo = uSubstrate;
	light = vec3(0.0);
	bevel = vec2(0.0);
	grating = vec2(0.0);
	vec2 via = vec2(floor(p / 11.0));
	float trace = step(0.62, hash(ivec3(int(via.y), 1, 9))) * step(0.3, hash(ivec3(int(floor(via.x / 7.0)), int(via.y), 8)));
	albedo = mix(albedo, uSram, 0.35 * trace * shown(abs(fract(p.y / 11.0) - 0.5) * 11.0 - 0.6));
	block((fract(p / 11.0) - 0.5) * 11.0, vec2(0.9), 0.9, uSubstrate * mix(2.0, 0.93, uOver), vec2(0.0));
	scene(p);

	vec3 lamp = vec3(lean * uHalf + vec2(90.0 * sin(uTime * 0.17), 70.0), 130.0);
	vec3 col = surface(normalize(eye - spot), normalize(lamp - spot));
	outColor = vec4(mix(col, uBase, smoothstep(1.02, 1.32, reach)), 1.0);
}`;
}
