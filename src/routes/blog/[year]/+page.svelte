<script lang="ts">
	import ArrowLeft from '~icons/lucide/arrow-left';
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { formatDate } from '#lib/components/format';

	let { data }: PageProps = $props();
</script>

<SiteHead
	title={`Posts from ${data.year}`}
	description={`An archive of posts from ${data.year}.`}
	canonicalPath={`/blog/${data.year}/`}
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<a
			class="mb-4 inline-flex items-center gap-1.5 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:text-accent"
			href="/blog/"
		>
			<ArrowLeft class="size-3.5" aria-hidden="true" />All posts
		</a>
		<h1 class="font-mono text-4xl font-bold tracking-[-0.03em] text-ink sm:text-5xl">
			{data.year}
		</h1>
		<p class="mt-3 text-base text-muted sm:text-lg">An archive of posts from {data.year}.</p>
	</header>

	{#if data.posts.length > 0}
		<ul class="mt-4 divide-y divide-border border-b border-border">
			{#each data.posts as post (post.url)}
				<li>
					<a
						class="group grid grid-cols-1 gap-2 py-5 text-ink no-underline transition-colors duration-150 hover:text-accent md:grid-cols-[10rem_minmax(0,1fr)_auto] md:items-baseline md:gap-8"
						href={post.url}
					>
						<time class="font-mono text-xs tabular-nums text-muted" datetime={post.date}>
							{formatDate(post.date)}
						</time>
						<span class="text-base font-semibold leading-snug">{post.title}</span>
						<ArrowUpRight
							class="hidden size-4 shrink-0 text-muted transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent md:inline-block"
							aria-hidden="true"
						/>
					</a>
				</li>
			{/each}
		</ul>
	{:else}
		<p class="mt-8 text-muted">No posts found.</p>
	{/if}
</div>
