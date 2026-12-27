// Every GPU the simulator models, read from the fact tables `lake exe facts`
// generates (docs/facts-<key>.json), so the page states what the simulator runs.

interface FactTable {
	part: string;
	name: string;
	sms: number;
	smsps: number;
	facts: { name: string; value: string }[];
}

export interface Part {
	key: string;
	name: string;
	target: string;
	sms: number;
	/** 32 lanes to each of an SM's partitions. */
	lanes: number;
	gpcSMs: number[];
	l2Bytes: number;
	dramBytesPerSecond: number;
}

const tables = import.meta.glob<FactTable>('../../../docs/facts-*.json', { eager: true, import: 'default' });

export const parts: Part[] = Object.values(tables).map((table) => {
	const fact = (name: string) => {
		const found = table.facts.find((entry) => entry.name === name);
		if (!found) throw new Error(`facts-${table.part}.json has no ${name}`);
		return found.value;
	};
	const gpcSMs = fact('gpcSMs').split(',').map(Number);
	if (gpcSMs.reduce((sum, count) => sum + count, 0) !== table.sms) throw new Error(`facts-${table.part}.json: its GPCs do not add up to ${table.sms} SMs`);
	return {
		key: table.part,
		name: table.name,
		target: fact('target'),
		sms: table.sms,
		lanes: table.sms * table.smsps * 32,
		gpcSMs,
		l2Bytes: Number(fact('mem.l2Bytes')),
		dramBytesPerSecond: Number(fact('mem.dramBytesPerSec')),
	};
});
