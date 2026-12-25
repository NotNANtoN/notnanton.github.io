<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import Award from '~icons/lucide/award';
	import Briefcase from '~icons/lucide/briefcase';
	import GraduationCap from '~icons/lucide/graduation-cap';
	import type { CVEntry } from '#lib/types';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();

	const generalInfoSection = $derived(data.sections.find((s) => s.type === 'map'));
	const mainSections = $derived(data.sections.filter((s) => s.type !== 'map'));
	const mastheadDetails = $derived(
		generalInfoSection
			? [...generalInfoSection.contents.map((e) => e.value).filter(Boolean), 'Hamburg, Germany']
			: ['Anton Orell Wiehe', 'Hamburg, Germany']
	);

	function sectionId(title: string) {
		return title
			.toLowerCase()
			.trim()
			.replace(/[^a-z0-9]+/g, '-')
			.replace(/(^-|-$)/g, '');
	}

	function entryLabel(entry: CVEntry) {
		return entry.name ?? entry.title ?? entry.value ?? entry.description?.join(', ') ?? '';
	}

	function bullets(entry: CVEntry) {
		return entry.items ?? entry.description ?? [];
	}

	let activeSection = $state<string>('');
	let navEl = $state<HTMLElement | null>(null);

	$effect(() => {
		const ids = [...mainSections.map((s) => sectionId(s.title)), 'publications-and-talks'];
		if (ids.length === 0) return;
		activeSection = ids[0];

		const supportsScrollTargetGroup =
			typeof CSS !== 'undefined' && CSS.supports('scroll-target-group: auto');

		if (supportsScrollTargetGroup && navEl) {
			const syncAriaCurrent = () => {
				const currentLink = navEl?.querySelector('a:target-current');
				const href = currentLink?.getAttribute('href');
				if (href?.startsWith('#')) {
					activeSection = href.slice(1);
				}
			};
			syncAriaCurrent();
			document.addEventListener('scrollend', syncAriaCurrent);
			return () => document.removeEventListener('scrollend', syncAriaCurrent);
		}

		const sections = ids
			.map((id) => document.getElementById(id))
			.filter((el): el is HTMLElement => el !== null);
		if (sections.length === 0) return;

		const observer = new IntersectionObserver(
			(entries) => {
				const visible = entries
					.filter((entry) => entry.isIntersecting)
					.sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
				if (visible[0]) {
					activeSection = visible[0].target.id;
				}
			},
			{ rootMargin: '-20% 0px -65% 0px', threshold: 0 }
		);
		sections.forEach((section) => observer.observe(section));
		return () => observer.disconnect();
	});
</script>

<SiteHead title="CV" description="Curriculum vitae of Anton Wiehe." canonicalPath="/cv/" />

<div class="wide-container">
	<!-- Editorial Swiss CV Masthead -->
	<header
		class="flex flex-col-reverse items-start justify-between gap-6 border-b border-border pb-8 pt-2 sm:flex-row sm:items-center lg:pt-4"
	>
		<div>
			<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Curriculum vitae</h1>
			<p class="mt-3 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-muted sm:text-base">
				{#each mastheadDetails as detail, idx (detail)}
					<span>{detail}</span>
					{#if idx < mastheadDetails.length - 1}
						<span aria-hidden="true" class="text-border-strong">·</span>
					{/if}
				{/each}
			</p>
		</div>
		<img
			class="size-24 shrink-0 rounded-2xl border border-border object-cover shadow-sm sm:size-28"
			src="/assets/img/face-zoom.png"
			alt="Portrait of Anton Wiehe"
			width="224"
			height="224"
			fetchpriority="high"
			decoding="async"
		/>
	</header>

	<div class="mt-10 grid gap-10 lg:grid-cols-[13rem_minmax(0,1fr)] lg:gap-16">
		{#if mainSections.length > 0}
			<aside class="lg:sticky lg:top-24 lg:self-start">
				<nav bind:this={navEl} class="scrollspy-nav" aria-label="CV sections">
					<ul class="space-y-1 border-l border-border">
						{#each mainSections as section (section.title)}
							{@const id = sectionId(section.title)}
							<li>
								<a
									class={[
										'-ml-px block border-l-2 py-1.5 pl-4 text-sm no-underline transition-colors duration-150 hover:text-ink',
										activeSection === id
											? 'target-current border-accent font-semibold text-ink'
											: 'border-transparent text-muted'
									]}
									href={`#${id}`}
									aria-current={activeSection === id ? 'true' : undefined}
								>
									{section.title}
								</a>
							</li>
						{/each}
						<li>
							<a
								class={[
									'-ml-px block border-l-2 py-1.5 pl-4 text-sm no-underline transition-colors duration-150 hover:text-ink',
									activeSection === 'publications-and-talks'
										? 'target-current border-accent font-semibold text-ink'
										: 'border-transparent text-muted'
								]}
								href="#publications-and-talks"
								aria-current={activeSection === 'publications-and-talks' ? 'true' : undefined}
							>
								Publications &amp; Talks
							</a>
						</li>
					</ul>
				</nav>
			</aside>
		{/if}

		<div class="min-w-0 divide-y divide-border">
			{#each mainSections as section (section.title)}
				{@const id = sectionId(section.title)}
				{@const lowerTitle = section.title.toLowerCase()}
				<section
					{id}
					tabindex="-1"
					class="scroll-mt-24 py-10 first:pt-0 focus:outline-none"
					aria-labelledby={`${id}-heading`}
				>
					<h2 id={`${id}-heading`} class="mb-6 text-xl font-semibold tracking-[-0.02em] text-ink">
						{section.title}
					</h2>

					{#if section.type === 'time_table'}
						<div class="divide-y divide-border">
							{#each section.contents as entry, index (entry.title ?? entry.year ?? index)}
								<div class="flex items-start gap-4 py-6 first:pt-0 last:pb-0 sm:gap-5">
									<div class="logo-tile mt-0.5 size-12 rounded-xl p-1.5" aria-hidden="true">
										{#if entry.logo}
											<img
												class="size-full object-contain"
												src={entry.logo}
												alt=""
												loading="lazy"
												decoding="async"
											/>
										{:else if lowerTitle.includes('education')}
											<GraduationCap class="size-6 text-slate-600" />
										{:else if lowerTitle.includes('award')}
											<Award class="size-6 text-slate-600" />
										{:else}
											<Briefcase class="size-6 text-slate-600" />
										{/if}
									</div>

									<div class="min-w-0 flex-1">
										<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
											{#if entry.title}
												<h3 class="text-base font-semibold leading-snug text-ink">{entry.title}</h3>
											{/if}
											{#if entry.year}
												<span class="shrink-0 font-mono text-xs tabular-nums text-muted">
													{entry.year}
												</span>
											{/if}
										</div>
										{#if entry.institution}
											{#if entry.url}
												<a
													class="group mt-1 inline-flex items-center gap-1 text-sm font-medium text-muted no-underline transition-colors duration-150 hover:text-accent"
													href={entry.url}
													target="_blank"
													rel="noreferrer"
												>
													{entry.institution}
													<ArrowUpRight
														class="size-3.5 text-muted transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent"
														aria-hidden="true"
													/>
												</a>
											{:else}
												<p class="mt-1 text-sm font-medium text-muted">{entry.institution}</p>
											{/if}
										{/if}
										{#if bullets(entry).length > 0}
											<ul class="mt-3 list-disc space-y-1.5 pl-4 text-sm leading-6 text-muted">
												{#each bullets(entry) as item (item)}<li>{item}</li>{/each}
											</ul>
										{/if}
									</div>
								</div>
							{/each}
						</div>
					{:else if section.type === 'nested_list'}
						<div class="grid gap-8 sm:grid-cols-2 lg:grid-cols-3">
							{#each section.contents as entry, index (entry.title ?? index)}
								<div>
									{#if entry.title}
										<h3 class="text-base font-semibold text-ink">{entry.title}</h3>
									{/if}
									{#if bullets(entry).length > 0}
										<ul class="mt-2.5 space-y-1.5 text-sm leading-6 text-muted">
											{#each bullets(entry) as item (item)}<li>{item}</li>{/each}
										</ul>
									{/if}
								</div>
							{/each}
						</div>
					{:else}
						<ul class="list-disc space-y-2 pl-5 text-sm leading-6 text-muted">
							{#each section.contents as entry, index (entryLabel(entry) || index)}
								<li>{entryLabel(entry)}</li>
							{/each}
						</ul>
					{/if}
				</section>
			{/each}

			<section
				id="publications-and-talks"
				tabindex="-1"
				class="scroll-mt-24 py-10 focus:outline-none"
				aria-labelledby="publications-and-talks-heading"
			>
				<h2
					id="publications-and-talks-heading"
					class="mb-5 text-xl font-semibold tracking-[-0.02em] text-ink"
				>
					Publications &amp; Talks
				</h2>
				<div class="grid gap-4 sm:grid-cols-2">
					<a
						href="/publications/"
						class="group flex items-center justify-between gap-4 rounded-xl border border-border bg-surface-raised p-5 no-underline transition-colors duration-150 hover:border-accent/60"
					>
						<div>
							<span class="block text-base font-semibold text-ink group-hover:text-accent">
								Publications
							</span>
							<span class="mt-0.5 block font-mono text-xs text-muted">
								{data.publicationsCount} papers &amp; theses
							</span>
						</div>
						<ArrowUpRight
							class="size-4 shrink-0 text-muted transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent"
							aria-hidden="true"
						/>
					</a>

					<a
						href="/talks/"
						class="group flex items-center justify-between gap-4 rounded-xl border border-border bg-surface-raised p-5 no-underline transition-colors duration-150 hover:border-accent/60"
					>
						<div>
							<span class="block text-base font-semibold text-ink group-hover:text-accent">
								Talks &amp; Posters
							</span>
							<span class="mt-0.5 block font-mono text-xs text-muted">
								{data.talksCount} talks, posters &amp; slams
							</span>
						</div>
						<ArrowUpRight
							class="size-4 shrink-0 text-muted transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-accent"
							aria-hidden="true"
						/>
					</a>
				</div>
			</section>
		</div>
	</div>
</div>
