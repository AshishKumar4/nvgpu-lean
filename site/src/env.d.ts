// Starlight's components, which it resolves as the site builds and declares no types for.
declare module 'virtual:starlight/components/*' {
	const component: (props: Record<string, unknown>) => unknown;
	export default component;
}
