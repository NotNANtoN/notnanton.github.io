<script lang="ts">
	interface Props {
		src: string;
		alt?: string;
		ratio?: string;
		fit?: 'cover' | 'contain';
		class?: string;
	}

	let { src, alt = '', ratio = '16/9', fit = 'cover', class: className = '' }: Props = $props();
</script>

<div
	class={['relative overflow-hidden bg-surface dark:bg-[#0f1117]', className]}
	style={`aspect-ratio: ${ratio};`}
>
	<img
		class={['block h-full w-full', fit === 'contain' ? 'object-contain' : 'object-cover']}
		{src}
		{alt}
		loading="lazy"
		decoding="async"
	/>
</div>
