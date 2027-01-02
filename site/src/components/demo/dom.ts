type Child = Node | string | false | undefined;

/** An element with its attributes and children. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attributes: Record<string, string> = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
	const element = document.createElement(tag);
	for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
	element.append(...children.filter((child): child is Node | string => child !== false && child !== undefined));
	return element;
}

export function part<E extends HTMLElement = HTMLElement>(root: ParentNode, name: string): E {
	const found = root.querySelector<E>(`[data-part='${name}']`);
	if (!found) throw new Error(`no part ${name}`);
	return found;
}

export const count = (value: number): string => value.toLocaleString('en-US');

/** Radio-like buttons: one of `buttons` pressed, its `data-value` handed to `chosen`. */
export function choice(root: HTMLElement, chosen: (value: string) => void): (value: string) => void {
	const buttons = [...root.querySelectorAll<HTMLButtonElement>('button[data-value]')];
	const press = (value: string) => {
		for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.value === value));
	};
	for (const button of buttons) {
		button.addEventListener('click', () => {
			press(button.dataset.value!);
			chosen(button.dataset.value!);
		});
	}
	return press;
}

/** Redraw what canvases took from the theme's colors when the theme changes. */
export function onTheme(redraw: () => void): void {
	new MutationObserver(redraw).observe(document.documentElement, { attributeFilter: ['data-theme'] });
}

/** Starts a part of the demo once it is well on the screen, and never before: the simulator is a 2 MB download. */
export function onceSeen(root: Element, start: () => void): void {
	const seen = new IntersectionObserver((entries) => {
		if (!entries.some((entry) => entry.isIntersecting)) return;
		seen.disconnect();
		start();
	}, { rootMargin: '-15% 0px' });
	seen.observe(root);
}
