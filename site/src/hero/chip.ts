// What the chip is doing: kernels launched on its SMs and the memory traffic they
// raise. A launch hands thread blocks to the GPCs in turn. Each SM that takes one
// runs all its lanes, then its threads diverge, and only the lanes in the active
// mask, the word, keep running.

import { random } from './gl';
import { DIE_HALF_HEIGHT, DIE_WIDTH, GPC, HBM, LINK_HALF, SM, SMS_PER_GPC, smOrigin } from './floorplan';

const DISPATCH = 1.9; // seconds for the first launch to reach every SM
const DIVERGE = 1.5; // how fast an SM's lanes fall to the active mask, per second
const PACKET_SPEED = 210; // lanes per second
const PACKETS = 90;

interface Packet {
	path: [number, number][];
	/** Path length up to each corner. */
	reach: number[];
	start: number;
}

/** Points along each packet, head first, and floats per point: position, then brightness. */
export const TRAIL = 12;
export const POINT_FLOATS = 3;

export class Chip {
	/** Per SM slot: how much of it runs every lane, how much runs the active mask, whether the part has it. */
	readonly state: Float32Array;
	readonly points = new Float32Array(PACKETS * TRAIL * POINT_FLOATS);
	/** How busy memory is, from 0 to 1. */
	traffic = 0;

	private readonly rand: () => number;
	/** Every enabled SM's slot, in the order a launch reaches them. */
	private readonly order: number[] = [];
	private readonly full: Float32Array;
	private readonly dispatched: Float32Array;
	private readonly pending: { slot: number; at: number; strength: number }[] = [];
	private packets: Packet[] = [];
	private now = 0;
	private nextJob = DISPATCH + 1;
	private nextKernel = DISPATCH + 2.5;

	constructor(gpcSMs: number[], seed: number) {
		this.rand = random(seed);
		const slots = gpcSMs.length * SMS_PER_GPC;
		this.state = new Float32Array(slots * 4);
		this.full = new Float32Array(slots);
		this.dispatched = new Float32Array(slots).fill(Infinity);
		for (let sm = 0; sm < SMS_PER_GPC; sm++) {
			gpcSMs.forEach((count, gpc) => {
				if (sm < count) this.order.push(gpc * SMS_PER_GPC + sm);
			});
		}
		this.order.forEach((slot, i) => {
			this.state[slot * 4 + 2] = 1;
			this.dispatched[slot] = 0.25 + (DISPATCH * i) / this.order.length;
			this.pending.push({ slot, at: this.dispatched[slot], strength: 1 });
		});
	}

	/** Skip to the state the first launch settles in. */
	settle(): void {
		this.pending.length = 0;
		this.now = DISPATCH + 4;
		this.advance(0, 0);
	}

	/** Launch around a point of the die: the SMs near it start first. */
	launch(x: number, y: number, radius: number, strength: number): void {
		for (const slot of this.order) {
			const [left, bottom] = smOrigin(Math.floor(slot / SMS_PER_GPC), slot % SMS_PER_GPC);
			const distance = Math.hypot(left + SM.width / 2 - x, bottom + SM.height / 2 - y);
			if (distance < radius) this.pending.push({ slot, at: this.now + distance / 130, strength: strength * (1 - (0.75 * distance) / radius) });
		}
	}

	/** Run the chip for `dt` seconds. `drained` is the share of its SMs that have finished. */
	advance(dt: number, drained: number): void {
		this.now += dt;
		if (this.now > this.nextJob) {
			this.nextJob = this.now + 0.05 + 0.25 * this.rand();
			this.pending.push({ slot: this.pick(), at: this.now, strength: 0.25 + 0.45 * this.rand() });
		}
		// Now and then a small kernel fills one GPC, SM by SM.
		if (this.now > this.nextKernel) {
			this.nextKernel = this.now + 1.6 + 2.4 * this.rand();
			const gpc = Math.floor(this.pick() / SMS_PER_GPC);
			const strength = 0.4 + 0.3 * this.rand();
			this.order
				.filter((slot) => Math.floor(slot / SMS_PER_GPC) === gpc)
				.forEach((slot, i) => this.pending.push({ slot, at: this.now + i * 0.035, strength }));
		}
		for (let i = this.pending.length - 1; i >= 0; i--) {
			const { slot, at, strength } = this.pending[i];
			if (at > this.now) continue;
			this.pending[i] = this.pending[this.pending.length - 1];
			this.pending.pop();
			this.full[slot] = Math.max(this.full[slot], strength);
			if (this.packets.length < PACKETS && this.rand() < 0.55) this.send(slot);
		}
		const decay = Math.exp(-DIVERGE * dt);
		const left = Math.ceil((1 - drained) * this.order.length);
		this.order.forEach((slot, i) => {
			this.full[slot] *= decay;
			const running = i < left ? 1 : 0;
			this.state[slot * 4] = this.full[slot] * running;
			this.state[slot * 4 + 1] = Math.min(1, Math.max(0, (this.now - this.dispatched[slot]) * 5)) * running;
		});
		this.move();
		this.traffic += (Math.min(1, this.packets.length / 26) - this.traffic) * (1 - Math.exp(-3 * dt));
	}

	private pick(): number {
		return this.order[Math.floor(this.rand() * this.order.length)];
	}

	/** A read from an SM: along its row to the GPC's edge, to the L2 between the GPCs, out to a stack of HBM. */
	private send(slot: number): void {
		const gpc = Math.floor(slot / SMS_PER_GPC);
		const sm = slot % SMS_PER_GPC;
		const [x, y] = smOrigin(gpc, sm);
		const side = x > 0 ? 1 : -1;
		const row = y + 0.2;
		const column = smOrigin(gpc, 0)[0] + (sm % GPC.columns < 2 ? 2 : 4) * SM.width - 0.4;
		const lane = (this.rand() - 0.5) * 2.4;
		const stack = Math.floor(this.rand() * 4);
		const port = -DIE_HALF_HEIGHT + HBM.pitch * (stack + 0.25 + 0.5 * this.rand());
		const edge = side * (LINK_HALF + DIE_WIDTH + HBM.gap / 2);
		const path: [number, number][] = [
			[x + SM.width / 2, row], [column, row], [column, lane], [edge, lane], [edge, port], [edge + side * (HBM.gap / 2 + HBM.width * this.rand()), port],
		];
		const reach = [0];
		for (let i = 1; i < path.length; i++) reach.push(reach[i - 1] + Math.abs(path[i][0] - path[i - 1][0]) + Math.abs(path[i][1] - path[i - 1][1]));
		this.packets.push({ path, reach, start: this.now });
	}

	private move(): void {
		this.points.fill(0);
		this.packets = this.packets.filter(({ reach, start }) => (this.now - start) * PACKET_SPEED < reach[reach.length - 1] + TRAIL * 2);
		this.packets.forEach(({ path, reach, start }, p) => {
			for (let k = 0; k < TRAIL; k++) {
				const at = (this.now - start) * PACKET_SPEED - k * 1.15;
				const total = reach[reach.length - 1];
				if (at < 0 || at > total) continue;
				let i = 1;
				while (reach[i] < at) i++;
				const f = (at - reach[i - 1]) / Math.max(1e-6, reach[i] - reach[i - 1]);
				const o = (p * TRAIL + k) * POINT_FLOATS;
				this.points[o] = path[i - 1][0] + (path[i][0] - path[i - 1][0]) * f;
				this.points[o + 1] = path[i - 1][1] + (path[i][1] - path[i - 1][1]) * f;
				this.points[o + 2] = (1 - k / TRAIL) ** 1.6 * Math.min(1, (total - at) / 12);
			}
		});
	}
}
