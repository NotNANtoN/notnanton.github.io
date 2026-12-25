<script lang="ts">
	import ArrowLeft from '~icons/lucide/arrow-left';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { formatDate } from '#lib/components/format';

	let { data }: PageProps = $props();
</script>

<SiteHead
	title={data.item.title}
	description={`News: ${data.item.title}`}
	canonicalPath={data.item.url}
/>

<div class="page-container pt-2 lg:pt-4">
	<a
		class="mb-6 inline-flex items-center gap-1.5 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:text-accent"
		href="/news/"
	>
		<ArrowLeft class="size-3.5" aria-hidden="true" />All news
	</a>
	<header class="border-b border-border pb-8">
		<time class="font-mono text-xs tabular-nums text-muted" datetime={data.item.date}>
			{formatDate(data.item.date)}
		</time>
		<h1 class="mt-3 text-3xl font-bold leading-tight tracking-[-0.035em] text-ink sm:text-4xl">
			{data.item.title}
		</h1>
	</header>
	<article class="prose prose-neutral mt-8 max-w-none dark:prose-invert">
		{@html data.item.html}
	</article>
</div>
