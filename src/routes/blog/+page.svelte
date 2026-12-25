<script lang="ts">
	import ArrowRight from '~icons/lucide/arrow-right';
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import PostCard from '#lib/components/PostCard.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { formatDate } from '#lib/components/format';
	import { site } from '#lib/site';

	let { data }: PageProps = $props();

	const featuredPost = $derived(data.posts[0]);
	const remainingPosts = $derived(data.posts.slice(1));
</script>

<SiteHead title="Blog" description={site.blogDescription} canonicalPath="/blog/" />

<div class="wide-container">
	<header class="pb-8 pt-2 lg:pt-4">
		<div class="flex flex-wrap items-end justify-between gap-4">
			<div>
				<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Blog</h1>
				<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
					Notes on robot learning, reinforcement learning, and building adaptive systems.
				</p>
			</div>
			<a
				class="group inline-flex items-center gap-1 text-sm font-semibold text-accent no-underline transition-colors duration-150 hover:text-accent-hover"
				href="/feed.xml"
			>
				RSS feed
				<ArrowUpRight
					class="size-4 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>
	</header>

	{#if data.tags.length > 0}
		<nav class="topic-rail mb-9" aria-label="Filter posts by topic">
			<a
				class="border-b-2 border-accent pb-3 text-sm font-semibold text-ink no-underline"
				href="/blog/"
				aria-current="page"
			>
				All
			</a>
			{#each data.tags as item (item.tag)}
				<a
					class="border-b-2 border-transparent pb-3 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:border-border-strong hover:text-ink"
					href={`/blog/tag/${encodeURIComponent(item.tag)}/`}
				>
					{item.tag}
				</a>
			{/each}
		</nav>
	{/if}

	{#if featuredPost}
		<article
			class="home-card featured-post-card group grid overflow-hidden rounded-2xl md:grid-cols-[1.2fr_1fr]"
		>
			{#if featuredPost.thumbnail}
				<div class="overflow-hidden bg-[#14161d]">
					<img
						class="block aspect-video h-full w-full object-cover transition-transform duration-300 ease-out group-hover:scale-[1.02]"
						src={featuredPost.thumbnail}
						alt=""
						fetchpriority="high"
						decoding="async"
					/>
				</div>
			{/if}
			<div class="flex flex-col justify-center p-7 sm:p-9 lg:p-11">
				<p class="font-mono text-xs tabular-nums text-muted">
					{formatDate(featuredPost.date)} · {featuredPost.readingTime}
				</p>
				<h2
					class="mt-3 text-xl font-semibold leading-[1.24] tracking-[-0.025em] text-ink sm:text-2xl"
				>
					<a
						class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
						href={featuredPost.url}
					>
						{featuredPost.title}
					</a>
				</h2>
				<p class="mt-3 line-clamp-3 text-sm leading-relaxed text-muted sm:text-[0.95rem]">
					{featuredPost.description}
				</p>
				<span
					class="mt-6 inline-flex items-center gap-1.5 text-sm font-semibold text-accent transition-colors duration-150 group-hover:text-accent-hover"
					aria-hidden="true"
				>
					Read essay
					<ArrowRight class="size-4 transition-transform duration-150 group-hover:translate-x-1" />
				</span>
			</div>
		</article>
	{:else}
		<p class="text-muted">No posts yet.</p>
	{/if}

	{#if remainingPosts.length > 0}
		<div class="mt-6 grid gap-6 md:grid-cols-2">
			{#each remainingPosts as post (post.url)}
				<PostCard {post} />
			{/each}
		</div>
	{/if}
</div>
