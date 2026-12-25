<script lang="ts">
	let { tags, linked = true }: { tags: string[]; linked?: boolean } = $props();
</script>

{#if tags.length > 0}
	<div class="flex flex-wrap items-center gap-x-4 gap-y-1.5">
		{#each tags as tag (tag)}
			{#if linked}
				<a
					class="font-mono text-xs text-muted no-underline transition-colors duration-150 hover:text-accent"
					href={`/blog/tag/${encodeURIComponent(tag)}/`}
				>
					#{tag}
				</a>
			{:else}
				<span class="font-mono text-xs text-muted">#{tag}</span>
			{/if}
		{/each}
	</div>
{/if}
