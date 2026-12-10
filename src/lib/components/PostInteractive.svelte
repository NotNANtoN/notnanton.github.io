<script lang="ts">
	type SymbolInfo = {
		title: string;
		color: string;
		body: string;
	};

	const SYMBOLS: Record<string, SymbolInfo> = {
		dircos: {
			title: 'Action Direction Cosine (DirCos)',
			color: '#60a5fa',
			body: 'Score in [-1, +1]. +1 means the policy moves in the exact same direction as the expert; 0 is orthogonal or frozen; negative means moving the wrong way.'
		},
		active_set: {
			title: 'Active motion steps (A)',
			color: '#60a5fa',
			body: 'Subset of steps where the demonstrator is genuinely moving (norm above threshold). Averaging only over A keeps idle pauses from diluting the metric.'
		},
		step_t: {
			title: 'Chunk timestep (t)',
			color: '#94a3b8',
			body: 'Index along a predicted action chunk (t = 0 ... H-2), evaluated across all held-out validation episodes.'
		},
		v_pred: {
			title: 'Predicted arm velocity (v̂ₜ)',
			color: '#34d399',
			body: 'Step-to-step joint change predicted by the policy in physical units (degrees), using continuous arm joints only (excluding binary gripper open/close).'
		},
		v_gt: {
			title: 'Expert arm velocity (v*ₜ)',
			color: '#a78bfa',
			body: 'Ground-truth step-to-step arm joint motion recorded in the held-out demonstration trajectory.'
		},
		norm: {
			title: 'L2 magnitude normalization',
			color: '#60a5fa',
			body: 'Dividing by both vector lengths removes speed differences, so moving 25% faster or slower along the right path is not penalized like in L2 loss.'
		},
		eps: {
			title: 'Motion noise floor (ε)',
			color: '#f87171',
			body: 'Fixed threshold (e.g. 1.0° per step) that filters out stationary holds and sensor jitter where direction is undefined.'
		},
		a_pred: {
			title: 'Predicted chunk actions (â)',
			color: '#34d399',
			body: 'Consecutive arm joint targets output by the policy inside a single action chunk; their difference gives instantaneous motion direction.'
		},
		a_gt: {
			title: 'Expert chunk actions (a*)',
			color: '#a78bfa',
			body: 'Consecutive ground-truth arm joint targets from the held-out demonstration episode.'
		}
	};

	let tooltipEl = $state<HTMLDivElement | null>(null);
	let activeInfo = $state<SymbolInfo | null>(null);
	let visible = $state(false);
	let tipLeft = $state(0);
	let tipTop = $state(0);

	$effect(() => {
		const article = document.querySelector('article.prose');
		if (!article) return;

		const cleanups: Array<() => void> = [];

		// Copy-to-clipboard buttons inside article code wrappers
		const copyButtons = Array.from(
			article.querySelectorAll<HTMLButtonElement>('.copy-btn[data-copy]')
		);
		for (const btn of copyButtons) {
			let resetTimer: number | undefined;
			const onCopy = async () => {
				const targetId = btn.dataset.copy;
				if (!targetId) return;
				const sourceEl = document.getElementById(targetId);
				if (!sourceEl) return;
				const text = (sourceEl.textContent ?? '').trimEnd();
				try {
					await navigator.clipboard.writeText(text);
				} catch {
					const textarea = document.createElement('textarea');
					textarea.value = text;
					textarea.style.position = 'fixed';
					textarea.style.opacity = '0';
					document.body.appendChild(textarea);
					textarea.select();
					document.execCommand('copy');
					textarea.remove();
				}
				const prev = btn.dataset.label ?? btn.textContent ?? 'Copy';
				btn.dataset.label = prev;
				btn.textContent = 'Copied!';
				btn.dataset.copied = 'true';
				window.clearTimeout(resetTimer);
				resetTimer = window.setTimeout(() => {
					btn.textContent = prev;
					delete btn.dataset.copied;
				}, 1400);
			};
			btn.addEventListener('click', onCopy);
			cleanups.push(() => {
				btn.removeEventListener('click', onCopy);
				window.clearTimeout(resetTimer);
			});
		}

		// Interactive math symbol tooltips + linked highlighting (WCAG 1.4.13 compliant)
		const vars = Array.from(article.querySelectorAll<HTMLElement>('.math-var[data-sym]'));
		if (vars.length > 0 && tooltipEl) {
			const tip = tooltipEl;
			const supportsPopover = 'popover' in HTMLElement.prototype;
			let hideTimer: number | undefined;
			let pinnedEl: HTMLElement | null = null;

			const clearHideTimer = () => {
				if (hideTimer !== undefined) {
					window.clearTimeout(hideTimer);
					hideTimer = undefined;
				}
			};

			const hideTip = () => {
				clearHideTimer();
				pinnedEl = null;
				for (const v of vars) {
					v.classList.remove('is-linked');
				}
				visible = false;
				if (supportsPopover && tip.matches(':popover-open')) {
					try {
						tip.hidePopover();
					} catch {
						// Ignore if already closed
					}
				}
			};

			const scheduleHide = () => {
				clearHideTimer();
				hideTimer = window.setTimeout(hideTip, 130);
			};

			const positionTip = (el: HTMLElement) => {
				const rect = el.getBoundingClientRect();
				const tipRect = tip.getBoundingClientRect();
				const width = tipRect.width || 280;
				const height = tipRect.height || 96;
				const left = Math.max(
					12,
					Math.min(window.innerWidth - width - 12, rect.left + rect.width / 2 - width / 2)
				);
				let top = rect.top - height - 10;
				if (top < 12) top = rect.bottom + 10;
				tipLeft = Math.round(left);
				tipTop = Math.round(top);
			};

			const showTip = (el: HTMLElement) => {
				const sym = el.dataset.sym;
				if (!sym) return;
				const info = SYMBOLS[sym];
				if (!info) return;

				clearHideTimer();
				for (const v of vars) {
					v.classList.toggle('is-linked', v.dataset.sym === sym);
				}
				activeInfo = info;
				visible = true;

				if (supportsPopover && !tip.matches(':popover-open')) {
					try {
						tip.showPopover();
					} catch {
						// Fallback handled by .visible class
					}
				}

				requestAnimationFrame(() => positionTip(el));
			};

			for (const el of vars) {
				const onEnter = () => {
					pinnedEl = null;
					showTip(el);
				};
				const onLeave = () => {
					if (!pinnedEl) scheduleHide();
				};
				const onFocus = () => showTip(el);
				const onBlur = () => {
					if (!pinnedEl) scheduleHide();
				};
				const onClick = (event: MouseEvent) => {
					event.stopPropagation();
					if (pinnedEl === el && visible) {
						hideTip();
					} else {
						pinnedEl = el;
						showTip(el);
					}
				};

				el.addEventListener('mouseenter', onEnter);
				el.addEventListener('mouseleave', onLeave);
				el.addEventListener('focus', onFocus);
				el.addEventListener('blur', onBlur);
				el.addEventListener('click', onClick);
				cleanups.push(() => {
					el.removeEventListener('mouseenter', onEnter);
					el.removeEventListener('mouseleave', onLeave);
					el.removeEventListener('focus', onFocus);
					el.removeEventListener('blur', onBlur);
					el.removeEventListener('click', onClick);
				});
			}

			// WCAG 1.4.13 Hoverable: moving pointer onto the tooltip keeps it open
			const onTipEnter = () => clearHideTimer();
			const onTipLeave = () => {
				if (!pinnedEl) scheduleHide();
			};
			tip.addEventListener('mouseenter', onTipEnter);
			tip.addEventListener('mouseleave', onTipLeave);

			// WCAG 1.4.13 Dismissible: Escape closes tooltip without moving focus/hover
			const onKeyDown = (event: KeyboardEvent) => {
				if (event.key === 'Escape' && visible) {
					hideTip();
				}
			};
			const onDocClick = (event: MouseEvent) => {
				if (tip.contains(event.target as Node)) return;
				hideTip();
			};
			const onScroll = () => {
				if (visible) hideTip();
			};

			document.addEventListener('keydown', onKeyDown);
			document.addEventListener('click', onDocClick);
			window.addEventListener('scroll', onScroll, { passive: true });
			cleanups.push(() => {
				tip.removeEventListener('mouseenter', onTipEnter);
				tip.removeEventListener('mouseleave', onTipLeave);
				document.removeEventListener('keydown', onKeyDown);
				document.removeEventListener('click', onDocClick);
				window.removeEventListener('scroll', onScroll);
				hideTip();
			});
		}

		return () => {
			for (const fn of cleanups) fn();
		};
	});
</script>

<div
	bind:this={tooltipEl}
	id="math-tooltip"
	popover="manual"
	class={['math-tooltip', visible && 'visible']}
	role="tooltip"
	aria-hidden={!visible}
	style={`left:${tipLeft}px;top:${tipTop}px;`}
>
	{#if activeInfo}
		<div class="math-tooltip-title">
			<span class="math-tooltip-dot" style={`background:${activeInfo.color};`}></span>
			<span>{activeInfo.title}</span>
		</div>
		<div class="math-tooltip-body">{activeInfo.body}</div>
	{/if}
</div>
