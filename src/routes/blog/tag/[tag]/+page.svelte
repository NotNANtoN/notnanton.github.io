<script lang="ts">
	import ArrowLeft from '~icons/lucide/arrow-left';
	import type { PageProps } from './$types';
	import PostCard from '#lib/components/PostCard.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();
</script>

<SiteHead
	title={`Topic: ${data.tag}`}
	description={`Posts tagged ${data.tag}.`}
	canonicalPath={`/blog/tag/${encodeURIComponent(data.tag)}/`}
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<a
			class="mb-4 inline-flex items-center gap-1.5 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:text-accent"
			href="/blog/"
		>
			<ArrowLeft class="size-3.5" aria-hidden="true" />All posts
		</a>
		<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">
			<span class="font-mono text-accent">#</span>{data.tag}
		</h1>
		<p class="mt-3 text-base text-muted sm:text-lg">
			{data.posts.length}
			{data.posts.length === 1 ? 'post' : 'posts'} filed under {data.tag}.
		</p>
	</header>

	<div class="mt-9 grid gap-6 md:grid-cols-2">
		{#each data.posts as post (post.url)}
			<PostCard {post} />
		{:else}
			<p class="text-muted">No posts found for this topic.</p>
		{/each}
	</div>
</div>
