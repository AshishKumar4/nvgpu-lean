import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import starlightLinksValidator from 'starlight-links-validator';
import { fonts } from './fonts.mjs';

export default defineConfig({
	site: 'https://nvgpu.dewml.dev',
	fonts,
	trailingSlash: 'always',
	markdown: {
		remarkPlugins: [remarkMath],
		rehypePlugins: [rehypeKatex],
	},
	integrations: [
		starlight({
			title: 'nvgpu-lean',
			description:
				'Executable Lean 4 specification and simulator for Ampere, Hopper, and Blackwell GPUs: PTX/SASS execution, cycle timing, SASS-to-CUDA lifting, drop-in emulated CUDA driver, and kernel proofs.',
			logo: { src: './src/assets/logo.svg' },
			favicon: '/favicon.svg',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/AshishKumar4/nvgpu-lean' }],
			lastUpdated: false,
			pagination: true,
			tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
			customCss: ['katex/dist/katex.min.css', './src/styles/theme.css'],
			expressiveCode: {
				themes: ['vitesse-dark', 'vitesse-light'],
				useStarlightUiThemeColors: true,
				styleOverrides: {
					borderRadius: '0.5rem',
					codeFontFamily: 'var(--nvgpu-font-mono)',
					codeFontSize: '0.8125rem',
					codeLineHeight: '1.65',
					uiFontFamily: 'var(--nvgpu-font)',
				},
				defaultProps: { wrap: false },
			},
			components: {
				Head: './src/components/starlight/Head.astro',
				Header: './src/components/starlight/Header.astro',
				Hero: './src/components/starlight/Hero.astro',
				PageTitle: './src/components/starlight/PageTitle.astro',
				Sidebar: './src/components/starlight/Sidebar.astro',
			},
			head: [
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#09130f', media: '(prefers-color-scheme: dark)' } },
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#fbfdfb', media: '(prefers-color-scheme: light)' } },
			],
			sidebar: [
				{
					label: 'Tutorials',
					items: [
						{ label: 'Running kernels on CPU', slug: 'tutorials/running-kernels' },
						{ label: 'Emulated CUDA with JAX & PyTorch', slug: 'tutorials/emulated-jax' },
						{ label: 'Proving a GPU kernel in Lean 4', slug: 'tutorials/proving-a-kernel' },
					],
				},
				{
					label: 'Guides',
					items: [
						{ label: 'Emulated CUDA & SASS lifting', slug: 'guides/emulated-cuda' },
						{ label: 'Silicon calibration & timing', slug: 'guides/calibration' },
						{ label: 'Memory model and kernel proofs', slug: 'guides/formal-proofs' },
					],
				},
				{
					label: 'Reference',
					items: [
						{ label: 'Supported GPUs & repository map', slug: 'reference/architecture' },
					],
				},
			],
			plugins: [
				starlightLinksValidator({
					errorOnFallbackPages: true,
					errorOnInconsistentLocale: true,
					errorOnInvalidHashes: true,
					errorOnLocalLinks: true,
				}),
			],
		}),
	],
});
