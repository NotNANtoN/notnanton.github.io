<script lang="ts">
	import ArrowUpRight from '~icons/lucide/arrow-up-right';
	import Github from '~icons/simple-icons/github';
	import type { PageProps } from './$types';
	import SiteHead from '#lib/components/SiteHead.svelte';

	let { data }: PageProps = $props();

	const lightCardParams =
		'hide_border=true&disable_animations=true&title_color=1b1822&icon_color=b509ac&text_color=5e596b&bg_color=ffffff';
	const darkCardParams =
		'hide_border=true&disable_animations=true&title_color=eeebf4&icon_color=e052d9&text_color=a69fb5&bg_color=211e2a';
</script>

<SiteHead
	title="Repositories"
	description="Open-source projects and GitHub repositories."
	canonicalPath="/repositories/"
/>

<div class="wide-container">
	<header class="border-b border-border pb-8 pt-2 lg:pt-4">
		<div class="flex flex-wrap items-end justify-between gap-4">
			<div>
				<h1 class="text-4xl font-bold tracking-[-0.04em] text-ink sm:text-5xl">Repositories</h1>
				<p class="mt-3 max-w-2xl text-base leading-relaxed text-muted sm:text-lg">
					Open-source projects, experiments, and tools shared on GitHub.
				</p>
			</div>
			<a
				class="group inline-flex items-center gap-2 text-sm font-semibold text-ink no-underline transition-colors duration-150 hover:text-accent"
				href="https://github.com/NotNANtoN"
				target="_blank"
				rel="noreferrer"
			>
				<Github width={16} height={16} aria-hidden="true" />
				github.com/NotNANtoN
				<ArrowUpRight
					class="size-4 text-accent transition-transform duration-150 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
					aria-hidden="true"
				/>
			</a>
		</div>
	</header>

	{#if data.repositories.users.length > 0}
		<section class="py-10" aria-labelledby="github-users-heading">
			<h2 id="github-users-heading" class="mb-5 text-xl font-semibold tracking-[-0.02em] text-ink">
				Profile overview
			</h2>
			<div class="grid gap-5 md:grid-cols-2">
				{#each data.repositories.users as username (username)}
					<a
						class="home-card home-post-card block overflow-hidden rounded-2xl p-2 no-underline"
						href={`https://github.com/${username}`}
						target="_blank"
						rel="noreferrer"
					>
						<p class="sr-only">GitHub profile for {username}</p>
						<img
							class="block w-full dark:hidden"
							src={`https://github-readme-stats.vercel.app/api/?username=${encodeURIComponent(username)}&show_icons=true&${lightCardParams}`}
							alt={username}
						/>
						<img
							class="hidden w-full dark:block"
							src={`https://github-readme-stats.vercel.app/api/?username=${encodeURIComponent(username)}&show_icons=true&${darkCardParams}`}
							alt={username}
						/>
					</a>
				{/each}
			</div>
		</section>
	{/if}

	<section class="border-t border-border pt-10" aria-labelledby="github-repositories-heading">
		<h2
			id="github-repositories-heading"
			class="mb-5 text-xl font-semibold tracking-[-0.02em] text-ink"
		>
			Pinned repositories
		</h2>
		{#if data.repositories.repos.length > 0}
			<div class="grid gap-5 md:grid-cols-2">
				{#each data.repositories.repos as repository (repository)}
					{@const [owner, repo] = repository.split('/')}
					{@const showOwner = !data.repositories.users.includes(owner)}
					<a
						class="home-card home-post-card block overflow-hidden rounded-2xl p-2 no-underline"
						href={`https://github.com/${repository}`}
						target="_blank"
						rel="noreferrer"
					>
						<img
							class="block w-full dark:hidden"
							src={`https://github-readme-stats.vercel.app/api/pin/?username=${encodeURIComponent(owner)}&repo=${encodeURIComponent(repo)}&show_owner=${showOwner}&${lightCardParams}`}
							alt={repository}
							loading="lazy"
							decoding="async"
						/>
						<img
							class="hidden w-full dark:block"
							src={`https://github-readme-stats.vercel.app/api/pin/?username=${encodeURIComponent(owner)}&repo=${encodeURIComponent(repo)}&show_owner=${showOwner}&${darkCardParams}`}
							alt={repository}
							loading="lazy"
							decoding="async"
						/>
					</a>
				{/each}
			</div>
		{:else}
			<p class="text-muted">No repositories listed.</p>
		{/if}
	</section>
</div>
