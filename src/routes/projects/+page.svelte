<script lang="ts">
	import ArrowRight from '~icons/lucide/arrow-right';
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import type { ProjectMeta } from '#lib/types';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();

	const projectDomainMeta: Record<string, { area: string; context: string }> = {
		regulaido: { area: 'Medical AI', context: 'Pharos Labs' },
		'robot-rl': { area: 'Hardware', context: 'Real-World RL' },
		plazmapunk: { area: 'Product', context: '100k+ Creators' }
	};

	function metaFor(project: ProjectMeta) {
		return (
			projectDomainMeta[project.slug] ?? {
				area: project.category.charAt(0).toUpperCase() + project.category.slice(1),
				context: 'Project'
			}
		);
	}

	// Highlight Regulaido in the wide horizontal showcase if present, followed by the remaining projects in a balanced 2-column row.
	const leadProject = $derived(
		data.projects.find((project) => project.slug === 'regulaido') ?? data.projects[0]
	);
	const secondaryProjects = $derived(
		data.projects.filter((project) => project.slug !== leadProject?.slug)
	);
</script>

<SiteHead
	title="Projects"
	description="Products and tools built or co-founded by Anton Wiehe."
	canonicalPath="/projects/"
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<div class="flex flex-wrap items-end justify-between gap-4">
			<div>
				<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Projects</h1>
				<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
					Products, tools, and hardware experiments I've built or co-founded.
				</p>
			</div>
			<a
				class="group inline-flex items-center gap-1.5 text-sm font-semibold text-ink no-underline transition-colors duration-150 hover:text-accent"
				href="/repositories/"
			>
				Open-source repositories
				<ArrowRight
					class="size-4 transition-transform duration-150 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>
	</header>

	{#if leadProject}
		{@const leadHref = leadProject.redirect ?? leadProject.url}
		{@const leadExternal = leadHref.startsWith('http')}
		{@const leadMeta = metaFor(leadProject)}
		<article
			class="home-card featured-post-card group mt-9 grid overflow-hidden rounded-2xl md:grid-cols-[1.15fr_1fr]"
		>
			{#if leadProject.img}
				<div class="overflow-hidden bg-surface">
					<img
						class="block aspect-video h-full w-full object-cover transition-transform duration-300 ease-out group-hover:scale-[1.02]"
						src={leadProject.img}
						alt=""
						fetchpriority="high"
						decoding="async"
					/>
				</div>
			{/if}
			<div class="flex flex-col justify-center p-7 sm:p-9 lg:p-11">
				<p class="inline-flex items-center gap-2 font-mono text-xs text-muted">
					<span class="size-1.5 rounded-full bg-accent" aria-hidden="true"></span>
					{leadMeta.area} · {leadMeta.context}
				</p>
				<h2 class="mt-3 text-2xl font-semibold tracking-[-0.025em] text-ink sm:text-3xl">
					<a
						class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
						href={leadHref}
						target={leadExternal ? '_blank' : undefined}
						rel={leadExternal ? 'noreferrer' : undefined}
					>
						{leadProject.title}
					</a>
				</h2>
				<p class="mt-3 text-sm leading-relaxed text-muted sm:text-[0.95rem]">
					{leadProject.description}
				</p>
				<span
					class="mt-6 inline-flex items-center gap-1 text-sm font-semibold text-accent transition-colors duration-150 group-hover:text-accent-hover"
					aria-hidden="true"
				>
					Explore
					<ArrowUpRight
						class="size-4 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
					/>
				</span>
			</div>
		</article>
	{:else}
		<p class="mt-8 text-muted">No projects available.</p>
	{/if}

	{#if secondaryProjects.length > 0}
		<div class="mt-6 grid gap-6 md:grid-cols-2">
			{#each secondaryProjects as project (project.slug)}
				{@const href = project.redirect ?? project.url}
				{@const isExternal = href.startsWith('http')}
				{@const meta = metaFor(project)}
				<article class="home-card home-post-card group flex flex-col overflow-hidden rounded-2xl">
					{#if project.img}
						<div class="overflow-hidden bg-surface">
							<img
								class="block aspect-video w-full object-cover transition-transform duration-300 ease-out group-hover:scale-[1.02]"
								src={project.img}
								alt=""
								loading="lazy"
								decoding="async"
							/>
						</div>
					{/if}
					<div class="flex flex-1 flex-col p-6">
						<p class="inline-flex items-center gap-2 font-mono text-xs text-muted">
							<span class="size-1.5 rounded-full bg-accent" aria-hidden="true"></span>
							{meta.area} · {meta.context}
						</p>
						<h2 class="mt-2.5 text-xl font-semibold tracking-[-0.02em] text-ink">
							<a
								class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
								{href}
								target={isExternal ? '_blank' : undefined}
								rel={isExternal ? 'noreferrer' : undefined}
							>
								{project.title}
							</a>
						</h2>
						<p class="mt-2.5 flex-1 text-sm leading-relaxed text-muted">
							{project.description}
						</p>
						<span
							class="mt-5 inline-flex items-center gap-1 text-sm font-semibold text-accent transition-colors duration-150 group-hover:text-accent-hover"
							aria-hidden="true"
						>
							Explore
							<ArrowUpRight
								class="size-4 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
							/>
						</span>
					</div>
				</article>
			{/each}
		</div>
	{/if}
</div>
