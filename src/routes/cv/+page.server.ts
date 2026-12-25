import { listPublications, listTalks, loadCV } from '#lib/server/content';
import type { PageServerLoad } from './$types';

export const load: PageServerLoad = () => ({
	sections: loadCV(),
	publicationsCount: listPublications().length,
	talksCount: listTalks().length
});
