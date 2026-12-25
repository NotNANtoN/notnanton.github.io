<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import PublicationItem from '#lib/components/PublicationItem.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { socials } from '#lib/site';

	let { data }: PageProps = $props();

	const scholarUrl = $derived(
		socials.find((item) => item.icon === 'scholar')?.url ??
			'https://scholar.google.com/citations?user=XAgRA8sAAAAJ'
	);
</script>

<SiteHead
	title="Publications"
	description="Research publications by Anton Wiehe."
	canonicalPath="/publications/"
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<div class="flex flex-wrap items-end justify-between gap-4">
			<div>
				<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Publications</h1>
				<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
					Peer-reviewed research and theses across medical AI, multimodal learning, and
					reinforcement learning.
				</p>
			</div>
			<a
				class="group inline-flex items-center gap-1 text-sm font-semibold text-ink no-underline transition-colors duration-150 hover:text-accent"
				href={scholarUrl}
				target="_blank"
				rel="noreferrer"
			>
				Google Scholar
				<ArrowUpRight
					class="size-4 text-accent transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>
	</header>

	<div class="divide-y divide-border">
		{#each data.groups as group (group.year)}
			<section
				class="grid grid-cols-1 gap-5 py-9 md:grid-cols-[7.5rem_minmax(0,1fr)] md:gap-8"
				aria-labelledby={`year-${group.year}`}
			>
				<h2
					id={`year-${group.year}`}
					class="font-mono text-base font-semibold tabular-nums text-ink md:pt-5"
				>
					{group.year}
				</h2>
				<div class="space-y-4">
					{#each group.publications as publication (publication.key)}
						<PublicationItem {publication} />
					{/each}
				</div>
			</section>
		{:else}
			<p class="py-10 text-muted">No publications available.</p>
		{/each}
	</div>
</div>
