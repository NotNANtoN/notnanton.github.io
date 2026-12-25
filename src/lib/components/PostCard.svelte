<script lang="ts">
	import ArrowRight from '~icons/lucide/arrow-right';
	import type { PostMeta } from '#lib/types';
	import { formatDate } from './format';

	let { post }: { post: PostMeta } = $props();
</script>

<article class="home-card home-post-card group flex h-full flex-col overflow-hidden rounded-2xl">
	{#if post.thumbnail}
		<div class="overflow-hidden bg-surface">
			<img
				class="block aspect-video w-full object-cover transition-transform duration-300 ease-out group-hover:scale-[1.02]"
				src={post.thumbnail}
				alt=""
				loading="lazy"
				decoding="async"
			/>
		</div>
	{:else}
		<div
			class="aspect-video w-full border-b border-border bg-gradient-to-br from-accent/10 via-surface to-surface"
		></div>
	{/if}
	<div class="flex flex-1 flex-col p-6">
		<p class="font-mono text-xs tabular-nums text-muted">
			{formatDate(post.date)} · {post.readingTime}
		</p>
		<h3 class="mt-2.5 text-xl font-semibold leading-snug tracking-[-0.02em] text-ink">
			<a
				class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
				href={post.url}
			>
				{post.title}
			</a>
		</h3>
		<p class="mt-2.5 line-clamp-2 text-sm leading-relaxed text-muted">
			{post.description}
		</p>
		<span
			class="mt-auto inline-flex items-center gap-1.5 pt-5 text-sm font-semibold text-accent transition-colors duration-150 group-hover:text-accent-hover"
			aria-hidden="true"
		>
			Read
			<ArrowRight class="size-4 transition-transform duration-150 group-hover:translate-x-1" />
		</span>
	</div>
</article>
