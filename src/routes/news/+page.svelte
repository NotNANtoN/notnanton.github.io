<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { formatDate } from '#lib/components/format';

	let { data }: PageProps = $props();
</script>

<SiteHead title="News" description="Recent updates from Anton Wiehe." canonicalPath="/news/" />

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">News</h1>
		<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
			Papers, talks, blog posts, and product milestones.
		</p>
	</header>

	<div class="divide-y divide-border">
		{#each data.items as item (item.slug)}
			<article class="grid grid-cols-1 gap-2 py-7 md:grid-cols-[10rem_minmax(0,1fr)] md:gap-8">
				<time class="font-mono text-xs tabular-nums text-muted md:pt-1" datetime={item.date}>
					{formatDate(item.date)}
				</time>
				<div class="min-w-0">
					<h2 class="text-lg font-semibold leading-snug tracking-[-0.015em] text-ink">
						{#if item.inline}
							{item.title}
						{:else}
							<a
								class="group inline-flex items-baseline gap-1.5 text-ink no-underline transition-colors duration-150 hover:text-accent"
								href={item.url}
							>
								<span>{item.title}</span>
								<ArrowUpRight
									class="size-3.5 shrink-0 translate-y-0.5 text-muted transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-accent"
									aria-hidden="true"
								/>
							</a>
						{/if}
					</h2>
					<div class="prose prose-sm prose-neutral mt-2.5 max-w-2xl dark:prose-invert">
						{@html item.html}
					</div>
				</div>
			</article>
		{:else}
			<p class="py-10 text-muted">No news so far.</p>
		{/each}
	</div>
</div>
