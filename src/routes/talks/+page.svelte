<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import ChevronDown from '~icons/lucide/chevron-down';
	import FileText from '~icons/lucide/file-text';
	import Presentation from '~icons/lucide/presentation';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();

	const firstTalk = $derived(data.groups[0]?.talks[0]);
	const defaultOpenKey = $derived(firstTalk ? `${firstTalk.year}-${firstTalk.title}` : '');
	let openTalks = $state<Record<string, boolean>>({});
	let initialized = $state(false);

	$effect(() => {
		if (!initialized && defaultOpenKey) {
			openTalks[defaultOpenKey] = true;
			initialized = true;
		}
	});

	function isTalkOpen(key: string): boolean {
		if (!initialized && key === defaultOpenKey) return true;
		return Boolean(openTalks[key]);
	}

	function toggleTalk(key: string) {
		if (!initialized && defaultOpenKey) {
			openTalks[defaultOpenKey] = true;
			initialized = true;
		}
		openTalks[key] = !openTalks[key];
	}

	function panelId(key: string): string {
		return (
			'talk-' +
			key
				.toLowerCase()
				.replace(/[^a-z0-9]+/g, '-')
				.replace(/(^-|-$)/g, '')
		);
	}
</script>

<SiteHead
	title="Talks"
	description="Conference presentations, posters, and invited talks."
	canonicalPath="/talks/"
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Talks</h1>
		<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
			Conference presentations, posters, science slams, and invited talks. Click any card to explore
			posters, notes, and recordings.
		</p>
	</header>

	<div class="divide-y divide-border">
		{#each data.groups as group (group.year)}
			<section
				class="grid grid-cols-1 gap-5 py-9 md:grid-cols-[7.5rem_minmax(0,1fr)] md:gap-8"
				aria-labelledby={`talks-${group.year}`}
			>
				<h2
					id={`talks-${group.year}`}
					class="font-mono text-base font-semibold tabular-nums text-ink md:pt-5"
				>
					{group.year}
				</h2>

				<div class="space-y-4">
					{#each group.talks as talk (talk.title + talk.date)}
						{@const key = `${talk.year}-${talk.title}`}
						{@const primaryLink =
							talk.links.find((link) => link.name.toLowerCase().includes('pdf')) ?? talk.links[0]}
						{@const hasDetails = Boolean(talk.description || talk.image || talk.links.length > 0)}
						{@const open = hasDetails && isTalkOpen(key)}
						{@const drawerId = panelId(key)}

						<article class="tactile-card overflow-hidden" data-open={open}>
							<div
								class="tactile-card-header flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:gap-5 sm:px-6 sm:py-5"
							>
								<div class="logo-tile size-12 rounded-xl p-2" aria-hidden="true">
									{#if talk.icon}
										<img
											class="size-full object-contain"
											src={talk.icon}
											alt=""
											loading="lazy"
											decoding="async"
										/>
									{:else if talk.kind.toLowerCase() === 'poster'}
										<FileText class="size-5 text-slate-600" />
									{:else}
										<Presentation class="size-5 text-slate-600" />
									{/if}
								</div>

								<div class="min-w-0 flex-1">
									<p class="inline-flex items-center gap-2 font-mono text-xs text-muted">
										<span class="size-1.5 rounded-full bg-accent" aria-hidden="true"></span>
										{talk.kind} · {talk.date}
									</p>
									<h3
										class="mt-1 text-base font-semibold leading-snug tracking-[-0.015em] text-ink sm:text-[1.0625rem]"
									>
										{talk.title}
									</h3>
									<p class="mt-1 text-sm text-muted">{talk.venue}</p>
								</div>

								<div class="flex shrink-0 items-center justify-between gap-4 sm:justify-end">
									{#if talk.image && !open}
										<div
											class="poster-peek hidden h-14 w-10 overflow-hidden rounded-md border border-border bg-white shadow-sm sm:block"
											aria-hidden="true"
										>
											<img
												class="size-full object-cover object-top"
												src={talk.image}
												alt=""
												loading="lazy"
												decoding="async"
											/>
										</div>
									{/if}

									{#if hasDetails}
										<button
											type="button"
											class={[
												'row-toggle-btn inline-flex min-h-10 cursor-pointer items-center gap-2.5 rounded-full border pl-4 pr-2.5 text-sm font-semibold transition-colors duration-150',
												open
													? 'border-accent/55 bg-accent/8 text-accent'
													: 'border-border-strong bg-surface-raised text-ink hover:border-accent/60 hover:text-accent'
											]}
											aria-expanded={open}
											aria-controls={drawerId}
											onclick={() => toggleTalk(key)}
										>
											<span>Details</span>
											<span
												class={[
													'inline-flex size-6 items-center justify-center rounded-full transition-colors duration-150',
													open ? 'bg-accent text-white' : 'bg-surface text-muted'
												]}
												aria-hidden="true"
											>
												<ChevronDown
													class={[
														'size-3.5 transition-transform duration-200',
														open ? 'rotate-180' : ''
													]}
												/>
											</span>
										</button>
									{/if}
								</div>
							</div>

							{#if hasDetails}
								<div id={drawerId} class="drawer-grid" data-open={open} inert={!open}>
									<div>
										<div class="px-5 pb-5 sm:px-6 sm:pb-6">
											<div
												class="flex flex-col gap-5 rounded-xl border border-border/80 bg-surface/75 p-5 sm:flex-row sm:items-start sm:gap-6 sm:p-6"
											>
												{#if talk.image}
													<div class="w-40 shrink-0 sm:w-44">
														{#if primaryLink}
															<a
																class="group block overflow-hidden rounded-lg border border-border bg-white shadow-md transition-transform duration-200 hover:-rotate-1 hover:scale-[1.03]"
																href={primaryLink.url}
																target="_blank"
																rel="noreferrer"
																aria-label={`Open full poster for ${talk.title}`}
															>
																<img
																	class="block w-full"
																	src={talk.image}
																	alt={`Poster preview for ${talk.title}`}
																	loading={key === defaultOpenKey ? 'eager' : 'lazy'}
																	decoding="async"
																/>
															</a>
														{:else}
															<div
																class="overflow-hidden rounded-lg border border-border bg-white shadow-md"
															>
																<img
																	class="block w-full"
																	src={talk.image}
																	alt={`Poster preview for ${talk.title}`}
																	loading="lazy"
																	decoding="async"
																/>
															</div>
														{/if}
													</div>
												{/if}

												<div class="min-w-0 flex-1">
													{#if talk.description}
														<p class="max-w-2xl text-sm leading-7 text-ink/90 sm:text-[0.95rem]">
															{talk.description}
														</p>
													{/if}

													{#if talk.links.length > 0}
														<div class="mt-5 flex flex-wrap items-center gap-3">
															{#each talk.links as link, idx (link.url)}
																<a
																	class={[
																		'group inline-flex min-h-10 items-center gap-1.5 rounded-full px-5 py-2 text-sm font-semibold no-underline transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.98]',
																		idx === 0
																			? 'bg-accent text-white shadow-sm hover:bg-accent-hover hover:text-white'
																			: 'border border-border-strong bg-surface-raised text-ink hover:border-accent hover:text-accent'
																	]}
																	href={link.url}
																	target="_blank"
																	rel="noreferrer"
																>
																	<span>{link.name}</span>
																	<ArrowUpRight
																		class="size-4 transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
																		aria-hidden="true"
																	/>
																</a>
															{/each}
														</div>
													{/if}
												</div>
											</div>
										</div>
									</div>
								</div>
							{/if}
						</article>
					{/each}
				</div>
			</section>
		{:else}
			<p class="py-10 text-muted">No talks available.</p>
		{/each}
	</div>
</div>
