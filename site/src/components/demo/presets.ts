// What the demo runs: the kernels of public/demo/kernels (tools/wasm/fixtures.py) and the PTX of public/demo/ptx.

export const gpus = [
	{ key: 'b300', name: 'B300', target: 'sm_103a', year: 'Blackwell Ultra, 2025' },
	{ key: 'b200', name: 'B200', target: 'sm_100a', year: 'Blackwell, 2024' },
	{ key: 'h100', name: 'H100', target: 'sm_90a', year: 'Hopper, 2022' },
	{ key: 'a100-80', name: 'A100', target: 'sm_80', year: 'Ampere, 2020' },
] as const;

export type Gpu = (typeof gpus)[number];
export const gpuOf = (key: string): Gpu => gpus.find((gpu) => gpu.key === key)!;

export interface Kernel {
	/** Its launch spec, `<name>.json`, and the listing it names, `<code>.sass` and `.elf`. */
	name: string;
	code: string;
	/** What the spec reads besides. */
	files: string[];
	/** The source's path in the repository. */
	source: string;
	/** The one build there is for a GPU it has none for: what the simulator is then asked to run, and refuses. */
	only?: 'sm_100a' | 'sm_103a';
}

/** Where a kernel's spec for a GPU is, and the paths under /demo/ a run of it reads. */
export function specOf(kernel: Kernel, gpu: Gpu): { spec: string; files: string[] } {
	const target = kernel.only && !gpu.key.startsWith('b') ? kernel.only : gpu.target;
	const folder = `kernels/${target}`;
	return {
		spec: `/${folder}/${kernel.name}.json`,
		files: [`${folder}/${kernel.name}.json`, `${folder}/${kernel.code}.sass`, `${folder}/${kernel.code}.elf`,
			...kernel.files.map((file) => `kernels/${file}`)],
	};
}

const rotate = { code: 'rotate', files: ['rotate.in.bin', 'rotate.expected.bin'], source: 'examples/checks/rotate.cu' };
export const picture = {
	size: 128,
	tile: 16,
	fixed: { name: 'rotate', ...rotate } as Kernel,
	broken: { name: 'rotate_race', ...rotate } as Kernel,
};

/** A product in a kernel's output: `rows` by `cols` values from column `at` of rows `stride` apart. */
export interface Product {
	label: string;
	kind: string;
	rows: number;
	cols: number;
	at: number;
	stride: number;
	integer?: boolean;
	/** Its operands, where they are small enough numbers to write down: A is `rows` by `k`, B is `k` by `cols`. */
	operands?: { k: number; a: (i: number, k: number) => number; b: (k: number, j: number) => number };
}

export interface Tensor {
	id: string;
	title: string;
	lede: string;
	kernel: Kernel;
	products: Product[];
	/** The same kernel with its bug mended. */
	mended?: Kernel;
	/** The SM that runs the first block, where that is not SM 0. */
	core?: number;
	/** Whether to check every access for races. For tc5mx that takes five times as long as the run. */
	races: boolean;
	/** A GPU NVIDIA's compiler builds it for, where that is not the B300, whose refusal is beside the listings. */
	home?: Gpu['key'];
}

const fp16 = {
	k: 16,
	a: (i: number, k: number) => ((i + k) % 5) - 2,
	b: (k: number, j: number) => ((3 * k + j) % 7) - 3,
};
const byKind = (k: number, shift = 0) => ({
	k,
	a: (i: number, c: number) => ((i + 2 * c) % 5) - 2,
	b: (c: number, j: number) => ((3 * c + j) % 7) - 3 + shift,
});
const spec = (name: string): Kernel => ({
	name, code: name, files: [`${name}.expected.bin`], source: `examples/specs/${name}.cu`, only: 'sm_103a',
});
const restage = (name: string): Kernel => ({
	name, code: 'checks_tc', files: ['tc_restage.expected.bin'], source: 'examples/checks/checks_tc.cu', only: 'sm_103a',
});

export const tensors: Tensor[] = [
	{
		id: 'gemm',
		title: 'One multiply',
		lede: 'One tcgen05.mma instruction multiplies a 128 × 16 matrix by a 16 × 64 one. Point at a cell of C to see the row and column that made it.',
		kernel: spec('tcgen05_gemm'),
		races: true,
		products: [{ label: 'C', kind: 'FP16 in, FP32 out', rows: 128, cols: 64, at: 0, stride: 64, operands: fp16 }],
	},
	{
		id: 'pair',
		title: 'Two cores, one multiply',
		lede: 'Two neighbouring cores (SMs) join for one instruction: each holds half of A and half of B, and each gets half of C.',
		kernel: spec('tcgen05_pair'),
		// A pair goes to the first of the chip's larger GPCs, after the ten SMs of a smaller one.
		core: 10,
		races: true,
		products: [{ label: 'C', kind: 'FP16 in, FP32 out', rows: 256, cols: 64, at: 0, stride: 64, operands: fp16 }],
	},
	{
		id: 'kinds',
		title: 'Number formats',
		lede: 'The same kind of multiply in four formats, in one kernel. Fewer bits per number means more multiplies per cycle. The B300 gave up INT8, so this one is the B200’s.',
		kernel: { ...spec('tcgen05_kinds'), only: 'sm_100a' },
		races: true,
		home: 'b200',
		products: [
			{ label: 'TF32', kind: '32-bit storage, 8 deep', rows: 128, cols: 64, at: 0, stride: 256, operands: byKind(8) },
			{ label: 'FP8', kind: 'E4M3 × E5M2, 32 deep', rows: 128, cols: 64, at: 64, stride: 256, operands: byKind(32) },
			{ label: 'INT8', kind: 'signed × unsigned, 32 deep', rows: 128, cols: 64, at: 128, stride: 256, integer: true, operands: byKind(32, 3) },
			{ label: 'FP16', kind: 'A from tensor memory, 16 deep', rows: 128, cols: 64, at: 192, stride: 256, operands: byKind(16) },
		],
	},
	{
		id: 'nvfp4',
		title: 'NVFP4 and MXFP8',
		lede: 'Blackwell’s 4-bit and 8-bit block-scaled formats: small blocks of numbers share a scale factor, which the tensor core applies as it multiplies.',
		kernel: { ...spec('tc5mx'), source: 'tests/diff/tc5mx.ptx' },
		races: false,
		products: [
			{ label: 'MXFP8', kind: 'E4M3, one scale per 32', rows: 128, cols: 64, at: 0, stride: 384 },
			{ label: 'FP4 × FP6', kind: 'no scales', rows: 128, cols: 64, at: 64, stride: 384 },
			{ label: 'NVFP4', kind: 'E2M1, one scale per 16', rows: 128, cols: 64, at: 128, stride: 384 },
			{ label: 'MXFP4', kind: 'E2M1, one scale per 32', rows: 128, cols: 64, at: 192, stride: 384 },
			{ label: 'MXFP6 × MXFP8', kind: 'A from tensor memory', rows: 128, cols: 64, at: 256, stride: 384 },
		],
	},
	{
		id: 'restage',
		title: 'A race that hides',
		lede: 'A thread overwrites one number of B while the tensor core may still be reading it. That number feeds a column this kernel never stores, so the output looks right and the bug stays hidden.',
		kernel: restage('tc_restage_race'),
		races: true,
		mended: restage('tc_restage_ordered'),
		products: [{ label: 'Column 0 of C, as 8 × 16', kind: 'FP16 in, FP32 out', rows: 8, cols: 16, at: 0, stride: 16 }],
	},
];

export interface Listing {
	id: string;
	title: string;
	lede: string;
	/** The lines that make a thread wait: commented out, the kernel races. */
	wait: string[];
	/** Its output: words, and how `ptx-audit` is told its launch. */
	integer: boolean;
	command: string;
	files: string[];
}

const ptx = (id: string, inputs: string[] = []) => [`ptx/${id}.json`, `ptx/${id}.expected.bin`, ...inputs.map((file) => `ptx/${file}`)];
export const listings: Listing[] = [
	{
		id: 'shared_sum',
		title: 'Add up 128 numbers',
		lede: '128 threads each put a number in shared memory. Thread 0 adds them. The right answer is 8,256.',
		wait: ['  bar.sync 0;'],
		integer: true,
		command: 'lake exe ptx-audit site/public/demo/ptx/shared_sum.ptx shared_sum 1 128 1 512 4',
		files: ptx('shared_sum'),
	},
	{
		id: 'copy_wait',
		title: 'Wait for the copy engine',
		lede: 'A hardware copy runs beside the threads. Each thread waits for it to land, then doubles one number.',
		wait: ['  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%landed], 0;', '  @!%ready bra wait;'],
		integer: true,
		command: 'lake exe ptx-audit site/public/demo/ptx/copy_wait.ptx copy_wait 1 128 1 512 512',
		files: ptx('copy_wait'),
	},
	{
		id: 'tensor_core',
		title: 'Drive the tensor core',
		lede: 'The matrix multiply of the tensor-core demo, written by hand. The threads wait for the tensor core, then store the product.',
		wait: ['  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %ready, [%finished], 0;', '  @!%ready bra wait;'],
		integer: false,
		command: 'lake exe ptx-audit site/public/demo/ptx/tensor_core.ptx tensor_core 1 128 1 6144 32768',
		files: ptx('tensor_core', ['tensor_core.in.bin']),
	},
];
