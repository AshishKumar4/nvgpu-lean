// The floorplan of a B200 in units of one lane: two dies joined in the middle,
// four GPCs to a die around a band of L2, five rows of two TPCs to a GPC, two SMs
// to a TPC, and four HBM stacks down either side. The number of SMs each GPC has
// enabled comes from the simulator's own facts (docs/facts-b200.json); where the
// blocks sit is drawn, not measured.

export const SM = { width: 18, height: 12 };
export const GPC = { columns: 4, rows: 5, gap: 4 };
export const SMS_PER_GPC = GPC.columns * GPC.rows;
const GPC_WIDTH = GPC.columns * SM.width;
const GPC_HEIGHT = GPC.rows * SM.height;
export const L2_HALF = 8; // half the height of the band of L2 between a die's GPCs
export const LINK_HALF = 5; // half the width of the link between the dies
export const DIE_WIDTH = 2 * GPC_WIDTH + GPC.gap;
export const DIE_HALF_HEIGHT = L2_HALF + GPC_HEIGHT;
export const HBM = { gap: 5, width: 31, pitch: (2 * DIE_HALF_HEIGHT) / 4 };

/** The lower left corner of each GPC. The first, the smallest on a B200, sits low on the left, under the page's copy. */
export const GPC_ORIGINS: [number, number][] = (() => {
	const right = LINK_HALF;
	const left = -LINK_HALF - DIE_WIDTH;
	const next = GPC_WIDTH + GPC.gap;
	const low = -DIE_HALF_HEIGHT;
	return [
		[left, low], [left + next, low], [right, low], [right + next, low],
		[right + next, L2_HALF], [right, L2_HALF], [left + next, L2_HALF], [left, L2_HALF],
	];
})();

/** Where the word goes: the middle of the right die's upper GPCs, and the lanes across them. */
export const WORD_HOME: [number, number] = [LINK_HALF + DIE_WIDTH / 2, L2_HALF + GPC_HEIGHT / 2];
export const WORD_LANES = DIE_WIDTH - 4;

/** The lower left corner of an SM. A TPC's two SMs sit side by side, and TPCs fill a GPC from its lower left. */
export function smOrigin(gpc: number, sm: number): [number, number] {
	const [x, y] = GPC_ORIGINS[gpc];
	return [x + (sm % GPC.columns) * SM.width, y + Math.floor(sm / GPC.columns) * SM.height];
}

/** The SM under a point of the die, as its index over whole GPCs, or -1. */
export function smAt(x: number, y: number): number {
	for (let gpc = 0; gpc < GPC_ORIGINS.length; gpc++) {
		const column = Math.floor((x - GPC_ORIGINS[gpc][0]) / SM.width);
		const row = Math.floor((y - GPC_ORIGINS[gpc][1]) / SM.height);
		if (column >= 0 && column < GPC.columns && row >= 0 && row < GPC.rows) return gpc * SMS_PER_GPC + row * GPC.columns + column;
	}
	return -1;
}
