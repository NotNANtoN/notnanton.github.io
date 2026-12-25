export function formatDate(value: string): string {
	const date = new Date(value);
	return new Intl.DateTimeFormat('en', {
		month: 'short',
		day: 'numeric',
		year: 'numeric',
		timeZone: 'UTC'
	}).format(date);
}

export function formatMonthYear(value: string): string {
	const date = new Date(value);
	return new Intl.DateTimeFormat('en', {
		month: 'short',
		year: 'numeric',
		timeZone: 'UTC'
	}).format(date);
}
