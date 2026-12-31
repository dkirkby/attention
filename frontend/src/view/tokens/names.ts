// How a token is named on screen, per domain. Numbered from 1, as in the hash.

import type { Domain, Example } from "../../model/types";

export function tokenNoun(dom: Domain): string {
  return dom.kind === "audio" ? "frame" : dom.kind === "image" ? "patch" : "word";
}

/** "16 patches", "12 words". */
export function tokenNouns(dom: Domain): string {
  return dom.kind === "image" ? "patches" : `${tokenNoun(dom)}s`;
}

export function tokenName(dom: Domain, ex: Example, j: number): string {
  if (dom.kind === "image") return `patch ${ex.tokens[j]}`;
  // audio labels are terse ("F4", "(F4)" for an echo, "·"): name a frame by what it holds
  const what = dom.kind === "audio" ? (ex.token_kind?.[j] ?? ex.tokens[j]) : ex.tokens[j];
  return `${tokenNoun(dom)} ${j + 1} (${what})`;
}

/** The short label drawn on the token itself. */
export function tokenLabel(ex: Example, j: number): string {
  return ex.tokens[j];
}

/** The name plus what the token holds, where the snapshot says: "patch #8 (star)". */
export function tokenDesc(dom: Domain, ex: Example, j: number): string {
  const kind = ex.token_kind?.[j];
  if (!kind) return tokenName(dom, ex, j);
  const head = dom.kind === "image" ? `patch ${ex.tokens[j]}` : `${tokenNoun(dom)} ${j + 1}`;
  return `${head} (${kind})`;
}
