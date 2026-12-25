<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import BookOpen from '~icons/lucide/book-open';
	import Check from '~icons/lucide/check';
	import ChevronDown from '~icons/lucide/chevron-down';
	import Copy from '~icons/lucide/copy';
	import type { Publication } from '#lib/types';
	import { site } from '#lib/site';

	let { publication }: { publication: Publication } = $props();
	let open = $state(false);
	let allAuthors = $state(false);
	let copied = $state(false);

	const primaryLink = $derived(publication.links[0]);
	const extraLinks = $derived(publication.links.slice(1));
	const visibleAuthors = $derived(
		allAuthors ? publication.authors : publication.authors.slice(0, 6)
	);
	const remainingAuthors = $derived(Math.max(0, publication.authors.length - 6));
	const drawerId = $derived(`pub-${publication.key}`);

	function venueTag(pub: Publication): string {
		if (!pub.abbr) return pub.type;
		if (pub.abbr === 'BRAIN') return 'Brain';
		if (pub.abbr === 'AACL') return 'AACL-IJCNLP';
		return pub.abbr;
	}

	function isOwnName(author: string): boolean {
		return new RegExp(`\\b${site.lastName}\\b`, 'i').test(author);
	}

	async function copyBibtex() {
		if (!navigator.clipboard) return;
		await navigator.clipboard.writeText(publication.bibtex);
		copied = true;
		window.setTimeout(() => (copied = false), 1800);
	}
</script>

<article class="tactile-card overflow-hidden" data-open={open}>
	<div
		class="tactile-card-header flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:gap-5 sm:px-6 sm:py-5"
	>
		<div class="logo-tile size-12 rounded-xl p-2" aria-hidden="true">
			{#if publication.venueIcon}
				<img
					class="size-full object-contain"
					src={publication.venueIcon}
					alt=""
					loading="lazy"
					decoding="async"
				/>
			{:else}
				<BookOpen class="size-5 text-slate-600" />
			{/if}
		</div>

		<div class="min-w-0 flex-1">
			<p class="inline-flex items-center gap-2 font-mono text-xs text-muted">
				<span class="size-1.5 rounded-full bg-accent" aria-hidden="true"></span>
				{venueTag(publication)}
			</p>
			<h3
				class="mt-1 text-base font-semibold leading-snug tracking-[-0.015em] text-ink sm:text-[1.0625rem]"
			>
				{publication.title}
			</h3>
			<p class="mt-1 text-sm text-muted">
				{@html publication.venueHtml}
			</p>
		</div>

		<div class="flex shrink-0 flex-wrap items-center gap-2.5">
			{#if primaryLink}
				<a
					class="group inline-flex min-h-10 items-center gap-1 rounded-full bg-accent px-4 py-2 text-sm font-semibold text-white no-underline shadow-sm transition-[background-color,transform] duration-150 hover:bg-accent-hover hover:text-white active:scale-[0.98]"
					href={primaryLink.url}
					target="_blank"
					rel="noreferrer"
				>
					<span>Paper</span>
					<ArrowUpRight
						class="size-3.5 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
						aria-hidden="true"
					/>
				</a>
			{/if}

			<button
				type="button"
				class={[
					'row-toggle-btn inline-flex min-h-10 cursor-pointer items-center gap-2 rounded-full border pl-4 pr-2.5 text-sm font-semibold transition-colors duration-150',
					open
						? 'border-accent/55 bg-accent/8 text-accent'
						: 'border-border-strong bg-surface-raised text-ink hover:border-accent/60 hover:text-accent'
				]}
				aria-expanded={open}
				aria-controls={drawerId}
				onclick={() => (open = !open)}
			>
				<span>BibTeX</span>
				<span
					class={[
						'inline-flex size-6 items-center justify-center rounded-full transition-colors duration-150',
						open ? 'bg-accent text-white' : 'bg-surface text-muted'
					]}
					aria-hidden="true"
				>
					<ChevronDown
						class={['size-3.5 transition-transform duration-200', open ? 'rotate-180' : '']}
					/>
				</span>
			</button>
		</div>
	</div>

	<div id={drawerId} class="drawer-grid" data-open={open} inert={!open}>
		<div>
			<div class="px-5 pb-5 sm:px-6 sm:pb-6">
				<div class="rounded-xl border border-border/80 bg-surface/75 p-5 sm:p-6">
					<p class="text-sm leading-6 text-muted">
						{#each visibleAuthors as author, index (author + index)}
							{#if isOwnName(author)}
								<strong class="font-semibold text-ink">{author}</strong>
							{:else}
								{author}
							{/if}{index < visibleAuthors.length - 1 ? ', ' : ''}
						{/each}
						{#if !allAuthors && remainingAuthors > 0}
							<button
								type="button"
								class="ml-1 font-semibold text-accent hover:underline"
								onclick={() => (allAuthors = true)}
							>
								+{remainingAuthors} more
							</button>
						{:else if allAuthors && remainingAuthors > 0}
							<button
								type="button"
								class="ml-1 font-semibold text-accent hover:underline"
								onclick={() => (allAuthors = false)}
							>
								Show fewer
							</button>
						{/if}
					</p>

					{#if extraLinks.length > 0}
						<div class="mt-4 flex flex-wrap gap-2.5">
							{#each extraLinks as link (link.url)}
								<a
									class="inline-flex min-h-9 items-center gap-1.5 rounded-full border border-border-strong bg-surface-raised px-4 py-1.5 text-xs font-semibold text-ink no-underline transition-colors duration-150 hover:border-accent hover:text-accent"
									href={link.url}
									target="_blank"
									rel="noreferrer"
								>
									{link.name}
									<ArrowUpRight width={13} height={13} aria-hidden="true" />
								</a>
							{/each}
						</div>
					{/if}

					<div class="relative mt-4">
						<pre
							class="max-h-72 overflow-auto rounded-xl border border-border bg-surface-raised p-4 pr-20 font-mono text-xs leading-5 text-ink"><code
								>{publication.bibtex}</code
							></pre>
						<button
							type="button"
							class="absolute right-2.5 top-2.5 inline-flex items-center gap-1.5 rounded-full border border-border-strong bg-surface px-3 py-1.5 text-xs font-semibold text-ink transition-colors duration-150 hover:border-accent hover:text-accent"
							aria-label={copied ? 'BibTeX copied' : 'Copy BibTeX'}
							onclick={copyBibtex}
						>
							{#if copied}
								<Check width={13} height={13} aria-hidden="true" />Copied
							{:else}
								<Copy width={13} height={13} aria-hidden="true" />Copy
							{/if}
						</button>
					</div>
				</div>
			</div>
		</div>
	</div>
</article>
