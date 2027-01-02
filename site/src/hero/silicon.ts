// Silicon, as the hero and the cards draw it: blocks with beveled rims, lit cells on
// top of them, and lines fine enough to split the light that falls on them into color.

import type { Program } from './gl';
import type { Palette } from './palette';

/**
 * A fragment shader's tools for it. A shader sets `albedo`, the color under everything,
 * and `px`, the lanes a pixel covers; lays blocks and wires over it and adds light; and
 * asks `surface` for the color the eye meets. Needs GLSL_HASH.
 */
export const GLSL_SILICON = `
uniform float uTime;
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

void add(vec3 color, float amount) {
	light = mix(light + color * amount, mix(light, color, min(amount, 1.0)), uOver);
	if (uOver > 0.5) albedo *= 1.0 - min(amount, 1.0);
}

// A moment's issue: bright when a warp issues, fading until the next one does.
float issue(int unit, int stream, float rate) {
	float beat = uTime * rate + hash(ivec3(unit, stream, 1)) * 16.0;
	return step(0.42, hash(ivec3(unit, stream, int(beat)))) * exp(-fract(beat) * 2.2);
}

// The color of it all, seen from toEye under a lamp toLight.
vec3 surface(vec3 toEye, vec3 toLight) {
	vec3 halfway = normalize(toEye + toLight);
	vec3 n = normalize(vec3(bevel * 0.7, 1.0));
	vec3 col = albedo * (uShine.x + uShine.y * max(dot(n, toLight), 0.0));
	float sheen = pow(max(dot(n, halfway), 0.0), 18.0);
	col += uShine.z * sheen * (0.25 + 0.75 * albedo);
	// Lines as fine as a wavelength split the sheen into colors that slide as the light or the view moves.
	float phase = dot(halfway.xy, vec2(grating.x, 1.0 - grating.x)) * grating.y + grating.x * 0.35;
	vec3 rainbow = cos(6.2831853 * (phase + vec3(0.0, 0.33, 0.67)));
	col += uShine.w * min(grating.y, 1.0) * (0.35 + 0.65 * sheen) * mix(0.5 + 0.5 * rainbow, 0.5 * rainbow, uOver);
	return col + light;
}`;

/** Set what the tools read, on the program in use. */
export function setSilicon(gl: WebGL2RenderingContext, { uniform }: Program, palette: Palette, seconds: number): void {
	gl.uniform1f(uniform('uTime'), seconds);
	gl.uniform3fv(uniform('uBase'), palette.base);
	gl.uniform3fv(uniform('uSubstrate'), palette.substrate);
	gl.uniform3fv(uniform('uPlate'), palette.plate);
	gl.uniform3fv(uniform('uMetal'), palette.metal);
	gl.uniform3fv(uniform('uSram'), palette.sram);
	gl.uniform3fv(uniform('uLane'), palette.lane);
	gl.uniform3fv(uniform('uHot'), palette.hot);
	gl.uniform3fv(uniform('uBank'), palette.bank);
	gl.uniform3fv(uniform('uRead'), palette.read);
	gl.uniform4fv(uniform('uShine'), palette.shine);
	gl.uniform1f(uniform('uOver'), palette.over);
}
