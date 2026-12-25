<script lang="ts">
	import { site, socials } from '#lib/site';
</script>

<footer class="mt-24 border-t border-border bg-surface/55">
	<div
		class="wide-container flex flex-col gap-6 py-10 text-sm text-muted sm:flex-row sm:items-end sm:justify-between"
	>
		<div>
			<p class="text-sm text-muted">{site.contactNote}</p>
			<ul class="mt-2.5 flex flex-wrap items-center gap-x-5 gap-y-2">
				{#each socials as link (link.url)}
					<li>
						<a
							class="font-medium text-ink no-underline transition-colors duration-150 hover:text-accent"
							href={link.url}
							target="_blank"
							rel="noreferrer"
						>
							{link.name}
						</a>
					</li>
				{/each}
			</ul>
		</div>
		<p class="text-xs leading-6 text-muted sm:text-right">
			© {new Date().getFullYear()}
			{site.name} · {@html site.footerText}
		</p>
	</div>
</footer>
