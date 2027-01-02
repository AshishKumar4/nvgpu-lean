import { part } from './dom';

export const seconds = (ms: number): string => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

/** Show a panel's command, copied when asked, and where its kernel's source is. */
export function command(root: HTMLElement, text: string, source?: string): void {
	part(root, 'command').textContent = text;
	if (source) part<HTMLAnchorElement>(root, 'link').href = `https://github.com/AshishKumar4/nvgpu-lean/blob/main/${source}`;
	const button = part<HTMLButtonElement>(root, 'copy');
	button.onclick = async () => {
		await navigator.clipboard.writeText(text);
		button.textContent = 'Copied';
		setTimeout(() => (button.textContent = 'Copy'), 1600);
	};
}
