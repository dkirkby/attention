// The semantic colors, by role. The values live once, in styles.css, as custom
// properties redefined for dark mode, so SVG uses `var(--q)` and a theme change
// repaints without a re-render. Only a canvas needs the resolved value, through
// `resolve`.
//
// Validated with the dataviz skill's palette validator, all pairs, in both
// themes and on both surfaces (notes/stage2.md). X slate is the neutral of the
// set and is checked for contrast only.

export const ROLE = {
  x: "var(--x)", // the token embeddings
  q: "var(--q)", // Q and W_Q
  k: "var(--k)", // K and W_K
  v: "var(--v)", // V and W_V; amber means only V
  alpha: "var(--alpha)", // α and the softmax
  ink: "var(--ink)",
  inkDim: "var(--ink-dim)",
  line: "var(--line)",
  surface: "var(--surface)",
} as const;

export type Role = keyof typeof ROLE;

/** The current value of a custom property, for canvas drawing. */
export function resolve(prop: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(prop).trim();
}
