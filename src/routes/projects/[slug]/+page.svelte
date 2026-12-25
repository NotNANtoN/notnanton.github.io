<script lang="ts">
	import ArrowLeft from '~icons/lucide/arrow-left';
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();
	const isExternal = $derived(data.project.redirect?.startsWith('http') ?? false);
</script>

<SiteHead
	title={data.project.title}
	description={data.project.description}
	canonicalPath={data.project.url}
	image={data.project.img}
/>

<svelte:head>
	{#if data.project.redirect}
		<meta http-equiv="refresh" content={`0; url=${data.project.redirect}`} />
	{/if}
</svelte:head>

{#if data.project.redirect}
	<div class="page-container py-12 text-center">
		<h1 class="text-4xl font-bold tracking-[-0.035em] text-ink">{data.project.title}</h1>
		<p class="mt-4 text-muted">Redirecting…</p>
		<a
			class="mt-6 inline-flex items-center gap-1 font-semibold text-accent no-underline hover:text-accent-hover"
			href={data.project.redirect}
			target={isExternal ? '_blank' : undefined}
			rel={isExternal ? 'noreferrer' : undefined}
		>
			Continue to project <ArrowUpRight width={16} height={16} />
		</a>
	</div>
{:else}
	<div class="page-container pt-2 lg:pt-4">
		<a
			class="mb-6 inline-flex items-center gap-1.5 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:text-accent"
			href="/projects/"
		>
			<ArrowLeft class="size-3.5" aria-hidden="true" />All projects
		</a>
		<header class="border-b border-border pb-8">
			<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">
				{data.project.title}
			</h1>
			<p class="mt-4 text-lg leading-relaxed text-muted">{data.project.description}</p>
		</header>
		{#if data.project.img}
			<figure class="my-8 overflow-hidden rounded-2xl border border-border bg-surface">
				<img
					class="block aspect-video w-full object-cover"
					src={data.project.img}
					alt={data.project.title}
					fetchpriority="high"
					decoding="async"
				/>
			</figure>
		{/if}
		<article class="prose prose-neutral max-w-none dark:prose-invert">
			{@html data.project.html}
		</article>
	</div>
{/if}
