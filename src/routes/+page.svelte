<script lang="ts">
	import ArrowRight from '~icons/lucide/arrow-right';
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import type { PageProps } from './$types';
	import { site } from '#lib/site';
	import PostCard from '#lib/components/PostCard.svelte';
	import SiteHead from '#lib/components/SiteHead.svelte';
	import { formatDate, formatMonthYear } from '#lib/components/format';
	import type { Publication } from '#lib/types';

	let { data }: PageProps = $props();

	const featuredPost = $derived(data.posts[0]);
	const secondaryPosts = $derived(data.posts.slice(1));

	const focusTracks = [
		{
			label: 'Medical AI',
			detail: 'Pharos Labs / Regulaido',
			href: '/projects/regulaido/'
		},
		{
			label: 'Robot Learning',
			detail: 'Real-world SO-101 manipulation',
			href: '/blog/tag/robotics/'
		},
		{
			label: 'LLM Pretraining',
			detail: 'Float-master-free 1.58-bit (Notch)',
			href: '#about-bio'
		}
	];

	function venueLabel(pub: Publication): string {
		if (!pub.abbr) return pub.type;
		if (pub.abbr === 'BRAIN') return 'Brain';
		if (pub.abbr === 'AACL') return 'AACL-IJCNLP';
		return pub.abbr;
	}

	function primaryPaperUrl(pub: Publication): string {
		return pub.links[0]?.url ?? '/publications/';
	}

	function isOwnName(author: string): boolean {
		return new RegExp(`\\b${site.lastName}\\b`, 'i').test(author);
	}
</script>

<SiteHead title="About" description={site.description} canonicalPath="/" />

<div class="wide-container">
	<!-- Editorial asymmetric hero -->
	<section
		class="grid grid-cols-1 items-center gap-10 pt-2 pb-14 md:grid-cols-[minmax(0,1fr)_18.5rem] lg:grid-cols-[minmax(0,1fr)_21.5rem] lg:gap-16 lg:pt-6 lg:pb-16"
	>
		<div class="max-w-2xl">
			<h1
				class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl lg:text-[3.75rem] lg:leading-[1.03]"
			>
				{site.name}
			</h1>
			<p
				class="home-subtitle mt-5 max-w-[35rem] text-lg leading-[1.6] text-muted sm:text-[1.1875rem]"
			>
				{@html data.about.subtitleHtml}
			</p>

			<div class="mt-8 flex flex-wrap items-start gap-x-8 gap-y-5">
				<a
					href={featuredPost?.url ?? '/blog/'}
					class="home-cta-primary group mt-0.5 inline-flex items-center gap-2.5 rounded-lg bg-ink px-5 py-3 text-sm font-semibold text-page no-underline shadow-[0_8px_20px_-10px_rgba(27,24,34,0.45)] hover:bg-accent hover:text-white dark:bg-[#eeebf4] dark:text-[#141219] dark:hover:bg-accent dark:hover:text-white"
				>
					Read latest research
					<ArrowRight
						class="size-4 transition-transform duration-150 group-hover:translate-x-0.5"
						aria-hidden="true"
					/>
				</a>

				<ul class="flex flex-col gap-1.5" aria-label="Focus areas">
					{#each focusTracks as track (track.href)}
						<li>
							<a
								href={track.href}
								class="group inline-flex items-center gap-2.5 text-sm text-muted no-underline transition-colors duration-150 hover:text-ink"
							>
								<span
									class="size-1.5 shrink-0 rounded-full bg-accent transition-transform duration-150 group-hover:scale-125"
									aria-hidden="true"
								></span>
								<span>
									<span class="font-medium text-ink group-hover:text-accent">{track.label}</span>
									<span class="mx-1 text-muted/70">·</span>{track.detail}
								</span>
							</a>
						</li>
					{/each}
				</ul>
			</div>
		</div>

		<figure class="mx-auto w-full max-w-[20rem] md:mx-0 md:max-w-none">
			<div
				class="overflow-hidden rounded-2xl bg-[#1a1310] shadow-[0_24px_54px_-24px_rgba(27,24,34,0.34)] ring-1 ring-black/8 dark:ring-white/10"
			>
				<img
					class="block aspect-[4/4.35] w-full object-cover object-[49%_18%]"
					src={data.about.profile.image}
					alt={site.name}
					width="1200"
					height="800"
					fetchpriority="high"
					decoding="async"
				/>
			</div>
			{#if data.about.profile.moreInfoHtml}
				<figcaption class="mt-2.5 text-right font-mono text-xs text-muted">
					{@html data.about.profile.moreInfoHtml.replace(/^<p>|<\/p>$/g, '')}
				</figcaption>
			{/if}
		</figure>
	</section>

	<!-- Editorial Bio + Recent Updates split -->
	<section
		id="about-bio"
		class="grid scroll-mt-24 grid-cols-1 gap-12 border-t border-border py-12 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)] lg:gap-0 lg:py-14"
		aria-label="Biography and recent updates"
	>
		<article class="home-bio lg:pr-12">
			{@html data.about.html}
		</article>

		<div class="lg:border-l lg:border-border lg:pl-12" aria-labelledby="news-heading">
			<div class="mb-4 flex items-baseline justify-between gap-4">
				<h2 id="news-heading" class="text-xl font-semibold tracking-[-0.02em] text-ink">
					Recent updates
				</h2>
				<a
					class="group inline-flex items-center gap-1 text-sm font-medium text-ink no-underline transition-colors duration-150 hover:text-accent"
					href="/news/"
				>
					All news
					<ArrowRight
						class="size-3.5 transition-transform duration-150 group-hover:translate-x-0.5"
						aria-hidden="true"
					/>
				</a>
			</div>

			{#if data.news.length > 0}
				<ul class="divide-y divide-border border-t border-border">
					{#each data.news as item (item.slug)}
						<li>
							{#if item.inline}
								<div class="flex items-baseline gap-4 py-3.5">
									<time
										class="w-[4.75rem] shrink-0 font-mono text-xs tabular-nums text-muted"
										datetime={item.date}
										title={formatDate(item.date)}
									>
										{formatMonthYear(item.date)}
									</time>
									<div class="min-w-0 flex-1 text-sm leading-6 text-ink">{@html item.html}</div>
								</div>
							{:else}
								<a
									class="group flex items-baseline gap-4 py-3.5 text-ink no-underline transition-colors duration-150 hover:text-accent"
									href={item.url}
								>
									<time
										class="w-[4.75rem] shrink-0 font-mono text-xs tabular-nums text-muted"
										datetime={item.date}
										title={formatDate(item.date)}
									>
										{formatMonthYear(item.date)}
									</time>
									<span class="min-w-0 flex-1 text-sm font-medium leading-snug">
										{item.title}
									</span>
									<ArrowUpRight
										class="mt-0.5 size-3.5 shrink-0 text-muted transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent"
										aria-hidden="true"
									/>
								</a>
							{/if}
						</li>
					{/each}
				</ul>
			{:else}
				<p class="text-sm text-muted">No news so far.</p>
			{/if}
		</div>
	</section>

	<!-- Latest Writing: Harmonious luminous lead card + 2-column editorial pair -->
	<section class="pt-6 lg:pt-8" aria-labelledby="latest-posts-heading">
		<div class="mb-6 flex items-baseline justify-between gap-4">
			<h2 id="latest-posts-heading" class="text-2xl font-semibold tracking-[-0.025em] text-ink">
				Latest writing
			</h2>
			<a
				class="group inline-flex items-center gap-1 text-sm font-medium text-ink no-underline transition-colors duration-150 hover:text-accent"
				href="/blog/"
			>
				All posts
				<ArrowRight
					class="size-3.5 transition-transform duration-150 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>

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
							loading="lazy"
							decoding="async"
						/>
					</div>
				{/if}
				<div class="flex flex-col justify-center p-7 sm:p-9 lg:p-11">
					<p class="font-mono text-xs tabular-nums text-muted">
						{formatDate(featuredPost.date)} · {featuredPost.readingTime}
					</p>
					<h3
						class="mt-3 text-xl font-semibold leading-[1.24] tracking-[-0.025em] text-ink sm:text-2xl"
					>
						<a
							class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
							href={featuredPost.url}
						>
							{featuredPost.title}
						</a>
					</h3>
					<p class="mt-3 line-clamp-3 text-sm leading-relaxed text-muted sm:text-[0.95rem]">
						{featuredPost.description}
					</p>
					<span
						class="mt-6 inline-flex items-center gap-1.5 text-sm font-semibold text-accent transition-colors duration-150 group-hover:text-accent-hover"
						aria-hidden="true"
					>
						Read essay
						<ArrowRight
							class="size-4 transition-transform duration-150 group-hover:translate-x-1"
						/>
					</span>
				</div>
			</article>
		{/if}

		{#if secondaryPosts.length > 0}
			<div class="mt-6 grid gap-6 md:grid-cols-2">
				{#each secondaryPosts as post (post.url)}
					<PostCard {post} />
				{/each}
			</div>
		{/if}
	</section>

	<!-- Selected Publications: Clickable Editorial Index -->
	<section class="mt-16 lg:mt-20" aria-labelledby="selected-papers-heading">
		<div class="mb-5 flex items-baseline justify-between gap-4">
			<h2 id="selected-papers-heading" class="text-2xl font-semibold tracking-[-0.025em] text-ink">
				Selected publications
			</h2>
			<a
				class="group inline-flex items-center gap-1 text-sm font-medium text-ink no-underline transition-colors duration-150 hover:text-accent"
				href="/publications/"
			>
				All publications
				<ArrowRight
					class="size-3.5 transition-transform duration-150 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>

		<div class="divide-y divide-border border-y border-border">
			{#each data.selectedPublications as publication (publication.key)}
				{@const paperUrl = primaryPaperUrl(publication)}
				{@const isExternal = paperUrl.startsWith('http')}
				<article
					class="home-card home-pub-row group -mx-3 grid grid-cols-1 gap-2 rounded-lg px-3 py-5 md:grid-cols-[11rem_minmax(0,1fr)_auto] md:items-baseline md:gap-8"
				>
					<p class="font-mono text-xs tabular-nums text-muted">
						{publication.year} · {venueLabel(publication)}
					</p>

					<div class="min-w-0">
						<h3 class="text-base font-semibold leading-snug text-ink">
							<a
								class="card-link text-ink no-underline transition-colors duration-150 group-hover:text-accent"
								href={paperUrl}
								target={isExternal ? '_blank' : undefined}
								rel={isExternal ? 'noreferrer' : undefined}
							>
								{publication.title}
							</a>
						</h3>
						<p class="mt-1.5 text-sm leading-relaxed text-muted">
							{#each publication.authors as author, idx (author + idx)}
								{#if isOwnName(author)}<span class="font-medium text-ink/85">
										{author}
									</span>{:else}{author}{/if}{#if idx < publication.authors.length - 1}, {' '}{/if}
							{/each}
						</p>
					</div>

					<span
						class="mt-1 inline-flex shrink-0 items-center gap-1 text-sm font-medium text-ink transition-colors duration-150 group-hover:text-accent md:mt-0 md:justify-end"
						aria-hidden="true"
					>
						Paper
						<ArrowUpRight
							class="size-3.5 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
						/>
					</span>
				</article>
			{/each}
		</div>
	</section>
</div>
