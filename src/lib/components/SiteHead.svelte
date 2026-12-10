<script lang="ts">
	import { site } from '#lib/site';

	let {
		title,
		description = site.description,
		canonicalPath,
		image
	}: {
		title: string;
		description?: string;
		canonicalPath: string;
		image?: string;
	} = $props();

	const canonical = $derived(`${site.url}${canonicalPath}`);
	const ogImage = $derived(
		image
			? image.startsWith('http')
				? image
				: `${site.url}${image}`
			: `${site.url}/assets/img/prof_pic.jpg`
	);
	const twitterCard = $derived(image ? 'summary_large_image' : 'summary');
</script>

<svelte:head>
	<title>{title} · {site.shortName}</title>
	<meta name="description" content={description} />
	<link rel="canonical" href={canonical} />
	<link
		rel="alternate"
		type="application/rss+xml"
		title={site.blogName}
		href={`${site.url}/feed.xml`}
	/>
	<meta property="og:title" content={`${title} · ${site.shortName}`} />
	<meta property="og:description" content={description} />
	<meta property="og:url" content={canonical} />
	<meta property="og:type" content="website" />
	<meta property="og:image" content={ogImage} />
	<meta name="twitter:card" content={twitterCard} />
	<meta name="twitter:title" content={`${title} · ${site.shortName}`} />
	<meta name="twitter:description" content={description} />
	<meta name="twitter:image" content={ogImage} />
</svelte:head>
