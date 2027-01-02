// PTX, colored: comments, directives, the lines that synchronize, opcodes, registers and numbers.

const escaped = (text: string) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const span = (kind: string, text: string) => `<span class="ptx-${kind}">${escaped(text)}</span>`;

const token = /(\/\/.*)|(@!?%?\w+)|(%[\w.]+)|(\b(?:0[xXfFdD][\da-fA-F]+|\d+)\b)|(\.?[A-Za-z_$][\w.:$]*)/g;
const waits = /^(bar|barrier|mbarrier|fence|membar|tcgen05\.(fence|wait|commit))\b/;

export function colored(source: string, marked: Map<number, string>): string {
	return source.split('\n').map((line, i) => {
		let opcode = false;
		let out = '';
		let at = 0;
		for (const found of line.matchAll(token)) {
			out += escaped(line.slice(at, found.index));
			at = found.index + found[0].length;
			const [text, comment, guard, register, number, word] = found;
			if (comment) out += span('comment', text);
			else if (guard) out += span('guard', text);
			else if (register) out += span('register', text);
			else if (number) out += span('number', text);
			else if (word?.startsWith('.')) out += span('directive', text);
			else if (!opcode && line[at] !== ':') {
				opcode = true;
				out += span(waits.test(text) ? 'wait' : 'opcode', text);
			} else out += escaped(text);
		}
		out += escaped(line.slice(at));
		return marked.has(i + 1) ? `<mark title="${escaped(marked.get(i + 1)!).replace(/"/g, '&quot;')}">${out || ' '}</mark>` : out;
	}).join('\n') + '\n';
}
