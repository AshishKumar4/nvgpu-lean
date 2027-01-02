// The four scenes, a fragment shader each, on one tilted board.

import { onBoard } from './look';

export interface Scene {
	fragment: string;
	/** The moment, in seconds, that stands for the scene when it cannot move. */
	still: number;
}

/** Warps issue a cycle at a time, one to a scheduler, and their loads ripple out to L1, L2 and DRAM and back. */
const simulate = onBoard(`
const float EDGE = 30.0; // where this cycle is drawn; the ones before it run off to the left
const float CYCLE = 13.0;
const float RATE = 4.0; // cycles a second
const float FLOOR = -66.0;
const int WARPS = 6; // to a scheduler

bool waits(int cycle, int row) {
	return hash(ivec3(row, (cycle + row * 3) / 9, 5)) < 0.34;
}
bool issues(int cycle, int row) {
	int scheduler = row / WARPS;
	int next = (cycle + int(hash(ivec3(cycle / 5, scheduler, 3)) * 6.0)) % WARPS;
	return row % WARPS == next && !waits(cycle, row) && hash(ivec3(cycle, scheduler, 4)) > 0.12;
}
// Loads on their way out, and on their way back with data.
vec2 ripple(vec2 p) {
	vec2 sum = vec2(0.0);
	float beat = uTime * 0.9 + 8.0;
	for (int k = 0; k < 5; k++) {
		float id = floor(beat) - float(k);
		float gone = (beat - id) / 0.9 * 130.0;
		vec2 from = vec2(EDGE, FLOOR + CYCLE * (floor(12.0 * hash(ivec3(int(id), 1, 6))) + 0.5));
		float level = hash(ivec3(int(id), 2, 6));
		float deep = level < 0.3 ? 48.0 : level < 0.62 ? 108.0 : 215.0;
		vec2 d = p - from;
		float far = length(d);
		float fan = bump(d.y, 15.0 + 0.55 * far) * step(0.0, d.x) * (1.0 - 0.45 * gone / (2.0 * deep));
		sum.x += fan * bump(far - gone, 9.0) * step(gone, deep);
		sum.y += fan * bump(far - 2.0 * deep + gone, 9.0) * step(deep, gone) * step(gone, 2.0 * deep);
	}
	return sum;
}
// Banks of a memory on top of a block.
void banks(vec2 center, vec2 size, float high, vec2 pitch, float fill) {
	float top = slab(center, size, 3.0, 0.0, high, uPlate, vec2(0.0));
	vec2 p = over(high);
	vec2 q = (p - center) / pitch;
	vec2 f = (fract(q) - 0.5) * pitch;
	if (top == 0.0 || edge(p - f - center, size - pitch * 0.5, 0.0) > 0.0) return;
	float cover = block(f, pitch * 0.5 - fill, 0.5, uSram, vec2(0.3, 0.45));
	vec2 wave = ripple(p - f);
	add(uBank, cover * min(wave.x, 1.0));
	add(uRead, cover * 0.75 * min(wave.y, 1.0));
}
void scene(vec2 p) {
	vec2 wave = ripple(p);
	add(uBank, 0.10 * min(wave.x, 1.0));
	add(uRead, 0.07 * min(wave.y, 1.0));

	float top = slab(vec2(EDGE - 400.0, 12.0), vec2(402.0, 84.0), 4.0, 0.0, 4.0, uPlate, vec2(0.0));
	p = over(4.0);
	float u = uTime * RATE + 40.0 - (EDGE - p.x) / CYCLE;
	int cycle = int(floor(u));
	float y = (p.y - FLOOR) / CYCLE;
	int row = int(floor(y));
	if (top > 0.0 && p.x < EDGE && row >= 0 && row < 2 * WARPS) {
		float cover = block((vec2(fract(u), fract(y)) - 0.5) * CYCLE, vec2(5.1, 4.9), 1.0, uMetal, vec2(0.0));
		float age = (EDGE - p.x) / CYCLE;
		if (issues(cycle, row)) {
			add(uLane, cover * (0.42 + 0.58 * exp(-age * 0.22)));
			light += uHot * cover * 0.6 * exp(-age * 0.9) * (1.0 - uOver);
		} else if (waits(cycle, row)) {
			add(uRead, cover * mix(0.10, 0.15, uOver));
		} else {
			add(uBank, cover * mix(0.07, 0.10, uOver));
		}
	}
	// This cycle.
	add(uLane, 0.8 * shown(abs(p.x - EDGE) - 0.7) * step(abs(p.y - 12.0), 82.0));

	banks(vec2(67.0, 12.0), vec2(14.0, 84.0), 5.0, vec2(12.5, 8.2), 1.1);
	banks(vec2(126.0, 12.0), vec2(27.0, 84.0), 5.0, vec2(17.2, 13.6), 1.5);
	for (int k = 0; k < 2; k++) banks(vec2(221.0, 55.0 - 86.0 * float(k)), vec2(48.0, 40.0), 13.0, vec2(10.2, 6.2), 0.9);

	// Two warps write one byte with nothing to order them.
	float turn = uTime / 10.0;
	float moment = fract(turn) * 10.0 - 4.6;
	if (moment > 0.0 && moment < 3.4) {
		vec2 hit = vec2(60.75, -3.6 + 8.2 * floor(7.0 * hash(ivec3(int(turn), 5, 5))));
		p = over(5.0);
		float strength = smoothstep(0.0, 0.25, moment) * (1.0 - smoothstep(2.6, 3.4, moment));
		float d = length(p - hit);
		float pulse = fract(moment * 0.9);
		add(uAlarm, strength * (shown(d - 3.4) + (1.0 - pulse) * shown(abs(d - 4.0 - 17.0 * pulse) - 0.7)));
		for (int k = 0; k < 2; k++) {
			vec2 w = wire(p, vec2(EDGE, FLOOR + CYCLE * (k == 0 ? 3.5 : 8.5)), hit);
			add(uAlarm, strength * 0.75 * shown(w.y - 0.6));
		}
	}
}`);

/** A Blackwell tile, too big for an older SM, comes apart into 16-row strips that helper thread blocks run side by side. */
const lift = onBoard(`
const vec2 TILE = vec2(-170.0, 12.0);
const vec2 STRIP = vec2(62.0, 6.4);
const float ROUND = 11.5;
vec2 host(int i) {
	return vec2(54.0 + 148.0 * float(i % 2), 58.0 - 92.0 * float(i / 2));
}
// The lanes of a strip, lit as it runs.
void lanes(vec2 p, int strip, float top, vec3 color, float amount) {
	if (top == 0.0) return;
	vec2 pitch = vec2(7.75, 3.2);
	vec2 q = p / pitch;
	vec2 f = (fract(q) - 0.5) * pitch;
	float cover = top * block(f, pitch * 0.5 - vec2(0.55, 0.42), 0.3, uMetal, vec2(0.0, 5.0));
	add(color, cover * amount * (0.55 + 0.45 * issue(strip * 64 + int(floor(q.x)) + 20, int(floor(q.y)) + 5, 3.0)));
}
void scene(vec2 p) {
	float moment = mod(uTime, ROUND);
	vec3 plate = mix(uPlate, uMetal, 0.85 * (1.0 - uOver));
	float top = slab(TILE, vec2(70.0, 75.0), 4.0, 0.0, 4.0, plate, vec2(0.0));
	p = over(4.0) - TILE;
	for (int i = 0; i < 8; i++) albedo = mix(albedo, uSubstrate, 0.75 * top * shown(edge(p - vec2(0.0, 59.5 - 17.0 * float(i)), STRIP + 1.0, 1.5)));
	for (int j = 0; j < 4; j++) {
		top = slab(host(j), vec2(69.0, 41.0), 4.0, 0.0, 4.0, plate, vec2(0.0));
		p = over(4.0) - host(j);
		// Its shared memory, in a row under the strips it holds.
		vec2 f = vec2((fract(p.x / 7.75) - 0.5) * 7.75, p.y + 32.0);
		if (abs(p.x) < 62.0) block(f, vec2(3.0, 3.0), 0.5, uSram, vec2(1.0, 7.0));
		for (int k = 0; k < 2; k++) albedo = mix(albedo, uSubstrate, 0.75 * top * shown(edge(p - vec2(0.0, 23.0 - 28.0 * float(k)), STRIP + 2.0, 2.0)));
	}
	float same = smoothstep(8.6, 8.9, moment) * (1.0 - smoothstep(9.3, 9.7, moment));
	for (int i = 0; i < 8; i++) {
		float k = float(i);
		vec2 home = TILE + vec2(0.0, 59.5 - 17.0 * k);
		vec2 away = host(i / 2) + vec2(0.0, 23.0 - 28.0 * float(i % 2));
		bool back = moment > 9.9;
		float s = back ? 0.0 : clamp((moment - 0.8 - 0.34 * k) / 1.7, 0.0, 1.0);
		float glide = s * s * (3.0 - 2.0 * s);
		float there = back ? smoothstep(0.0, 0.6, moment - 9.9 - 0.06 * k) : 1.0 - smoothstep(0.0, 0.35, moment - 9.4 - 0.04 * k);
		if (there < 0.03) continue;
		float low = 4.0 + 26.0 * sin(3.1415927 * glide);
		vec2 center = mix(home, away, glide);
		// It rises out of the plate that holds it, and sinks back in when it is done.
		float high = low + 5.0 * there;
		top = slab(center, STRIP, 1.0, low, high, mix(uSubstrate, uPlate * 1.25, there), vec2(0.0, 2.0 * there));
		float flying = smoothstep(0.0, 0.15, s) * (1.0 - smoothstep(0.85, 1.0, s));
		lanes(over(high) - center, i, top * there, mix(uLane, uBank, 0.8 * flying), mix(0.62, 1.0, max(s, same)));
		add(uHot, top * 0.35 * same * (1.0 - uOver));
	}
}`);

/** Eight emulated B200s run an all-gather round a ring: at each step every GPU hands one chunk on, until all hold all eight. */
const mesh = onBoard(`
const float BEAT = 1.3;
vec2 place(int i) {
	int column = i < 4 ? i : 7 - i;
	return vec2(-216.0 + 144.0 * float(column), i < 4 ? 55.0 : -33.0);
}
void scene(vec2 p) {
	float t = mod(uTime, 10.0 * BEAT) / BEAT;
	float steps = min(floor(t), 7.0); // finished
	float since = t - steps;
	// The links, a bundle of traces between neighbors.
	float across = min(abs(p.y - 55.0), abs(p.y + 33.0));
	float down = abs(abs(p.x) - 216.0);
	if (across < 9.0 && abs(p.x) < 216.0) {
		albedo = mix(uSubstrate, uSram, wires(p.y + 1.0, 4.0));
		grating = vec2(0.0, 3.0);
	}
	if (down < 9.0 && abs(p.y - 11.0) < 44.0) {
		albedo = mix(uSubstrate, uSram, wires(p.x, 4.0));
		grating = vec2(1.0, 3.0);
	}
	vec2 near = over(5.0);
	int column = int(clamp(floor((near.x + 288.0) / 144.0), 0.0, 3.0));
	int gpu = near.y > 11.0 ? column : 7 - column;
	float top = slab(place(gpu), vec2(57.0, 35.0), 3.0, 0.0, 5.0, uPlate, vec2(0.0));
	if (top > 0.0) {
		p = near - place(gpu);
		float side = sign(p.x);
		vec2 q = vec2(abs(p.x), p.y);
		// Four stacks of HBM down either side, and two dies of four chunks between them.
		float row = clamp(floor((p.y + 28.0) / 14.0), 0.0, 3.0);
		vec2 f = vec2(0.0, p.y + 28.0 - 14.0 * (row + 0.5));
		block(vec2(q.x - 43.0, f.y), vec2(8.5, 5.6), 0.8, uSram, vec2(0.5, 5.0));
		block(vec2(q.x - 14.5, p.y), vec2(13.5, 29.5), 1.2, uSubstrate, vec2(0.0));
		float cover = block(vec2(q.x - 14.5, f.y), vec2(11.5, 5.8), 0.8, uMetal, vec2(0.3, 6.0));
		int chunk = (side > 0.0 ? 4 : 0) + int(row);
		int hops = (gpu - chunk + 8) % 8;
		float held = float(hops) <= steps ? 1.0 : 0.0;
		float landed = float(hops) == steps && hops > 0 ? exp(-since * 2.5) : 0.0;
		float all = step(7.0, steps) * exp(-max(since - 0.1, 0.0) * 1.1);
		vec3 color = mix(uLane, uBank, 0.75 * float(chunk) / 7.0);
		// The chunk runs in lanes.
		float lane = 0.72 + 0.28 * shown(abs(fract(p.x / 3.0) - 0.5) * 3.0 - 0.9);
		add(color, cover * lane * held * (0.62 + 0.35 * max(landed, all)));
		light += uHot * cover * 0.7 * max(landed, 0.5 * all) * (1.0 - uOver);
	}
	if (steps < 7.0) for (int i = 0; i < 8; i++) {
		float s = smoothstep(0.08, 0.92, since);
		vec2 center = mix(place(i), place((i + 1) % 8), s);
		float low = 5.0 + 17.0 * sin(3.1415927 * s);
		top = slab(center, vec2(8.0, 5.0), 1.5, low, low + 5.0, uPlate, vec2(0.0));
		add(uRead, 0.9 * top * smoothstep(0.0, 0.12, since));
	}
}`);

/** A producer fills a ring of stages and a consumer drains it, a phase bit apart. Beside it, what each release puts before each acquire. */
const prove = onBoard(`
const vec2 RING = vec2(-178.0, 12.0);
const float RADIUS = 56.0;
const float STAGES = 8.0;
const float TURN = 6.2831853;
const float EVENT = 50.0;
const float FLOW = 26.0;

// A point of the ring: which stage it is on, and where on that stage.
vec3 stage(vec2 p) {
	float at = mod(atan(p.y, p.x) / TURN, 1.0) * STAGES;
	float r = length(p);
	return vec3((fract(at) - 0.5) * TURN / STAGES * r, r - RADIUS, floor(at));
}
float arc(vec3 s) {
	return edge(s.xy, vec2(0.5 * TURN / STAGES * (s.y + RADIUS) - 2.0, 12.0), 2.0);
}
void spark(float at, float radius, vec3 color) {
	float a = at / STAGES * TURN;
	vec2 center = RING + radius * vec2(cos(a), sin(a));
	float top = slab(center, vec2(5.0), 5.0, 3.0, 9.0, uPlate, vec2(0.0));
	add(color, top);
}
// How strongly event m holds: everything after a release keeps its light until the next one.
float after(float m) {
	return 0.22 + 0.78 * exp(-mod(m, 6.0) * 0.5);
}
void scene(vec2 p) {
	float flow = uTime * FLOW;
	float filled = uTime * FLOW / EVENT + 16.0; // stages the producer has begun
	float drained = filled - 3.6 - 1.3 * sin(uTime * 0.5);

	// The lattice first, as it lies on the board under the events.
	float open_ = smoothstep(-92.0, -66.0, p.x);
	float id = floor((p.x + flow) / EVENT);
	for (int k = -3; k <= 0; k++) {
		float m = id + float(k);
		float x = m * EVENT - flow;
		float beat = fract(uTime * 0.55 + m * 0.37);
		float hold = after(m);
		vec2 w = wire(p, vec2(x, 62.0), vec2(x + 0.5 * EVENT, 12.0));
		add(uLane, open_ * shown(w.y - 0.9) * (0.75 * hold + bump(w.x - beat, 0.12)));
		w = wire(p, vec2(x + 0.5 * EVENT, 12.0), vec2(x + EVENT, -38.0));
		add(uLane, open_ * shown(w.y - 0.9) * (0.75 * hold + bump(w.x - beat + 1.0, 0.12) + bump(w.x - beat, 0.12)));
		w = wire(p, vec2(x + EVENT, -38.0), vec2(x + 3.0 * EVENT, 62.0));
		add(uBank, open_ * shown(w.y - 0.6) * 0.42 * hold);
	}
	for (int row = 0; row < 3; row++) {
		float y = 62.0 - 50.0 * float(row);
		albedo = mix(albedo, uSram, 0.9 * open_ * shown(abs(p.y - y) - 0.8));
	}
	for (int row = 0; row < 3; row++) {
		float shift = 0.5 * EVENT * float(row);
		float m = round((over(3.0).x + flow - shift) / EVENT);
		vec2 center = vec2(m * EVENT - flow + shift, 62.0 - 50.0 * float(row));
		if (center.x < -72.0) continue;
		vec3 color = row == 0 ? uLane : row == 1 ? uRead : uBank;
		bool first = row == 0 && mod(m, 6.0) == 0.0;
		float top = row == 1
			? slab(center, vec2(2.6, 11.0), 1.5, 0.0, 7.0, uMetal, vec2(0.0))
			: slab(center, vec2(first ? 8.0 : 6.0), first ? 8.0 : 6.0, 0.0, 7.0, uMetal, vec2(0.0));
		add(color, top * (row == 1 ? 0.55 : 1.0) * after(m) * smoothstep(-72.0, -56.0, center.x));
	}

	// The ring.
	float wall = 1e3;
	for (int k = 0; k <= 5; k++) wall = min(wall, arc(stage(over(1.3 * float(k)) - RING)));
	stand(arc(stage(p - RING - vec2(2.0, -1.6))), 0.0, wall, uPlate);
	vec2 q = over(6.5) - RING;
	vec3 s = stage(q);
	float top = block(s.xy, vec2(0.5 * TURN / STAGES * (s.y + RADIUS) - 2.0, 12.0), 2.0, uMetal, vec2(0.3, 5.0));
	float last = floor((filled - s.z) / STAGES) * STAGES + s.z; // the fill this stage had last
	float along = s.x / (TURN / STAGES * (s.y + RADIUS)) + 0.5;
	float full = clamp((filled - last - along) * 14.0, 0.0, 1.0) * clamp((along - drained + last) * 14.0, 0.0, 1.0);
	vec3 phase = mod(last / STAGES - s.z / STAGES, 2.0) < 0.5 ? uLane : uBank;
	float cells = 0.7 + 0.3 * shown(abs(fract(s.y / 4.0) - 0.5) * 4.0 - 1.2);
	add(phase, top * cells * (0.07 + 0.85 * full));
	spark(filled, RADIUS + 21.0, uRead);
	spark(drained, RADIUS - 21.0, uLane);
	// The phase bit flips each time the producer comes round.
	vec3 bit = mod(floor(filled / STAGES), 2.0) < 0.5 ? uLane : uBank;
	top = slab(RING, vec2(11.0), 3.0, 0.0, 6.0, uMetal, vec2(0.0));
	add(bit, top * (0.5 + 0.5 * exp(-mod(filled, STAGES) * 0.9)));
}`);

/** Each card's scene, by the name its canvas carries. */
export const SCENES: Record<string, Scene> = {
	simulate: { fragment: simulate, still: 6.2 },
	lift: { fragment: lift, still: 3.1 },
	mesh: { fragment: mesh, still: 5.9 },
	prove: { fragment: prove, still: 5.0 },
};
