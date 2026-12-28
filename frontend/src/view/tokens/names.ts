// How a token is named on screen, per domain. Numbered from 1, as in the hash.

import type { Domain, Example } from "../../model/types";

export function tokenNoun(dom: Domain): string {
  return dom.kind === "audio" ? "frame" : dom.kind === "image" ? "patch" : "word";
}

export function tokenName(dom: Domain, ex: Example, j: number): string {
  if (dom.kind === "image") return `patch ${ex.tokens[j]}`;
  return `${tokenNoun(dom)} ${j + 1} (${ex.tokens[j]})`;
}

/** The short label drawn on the token itself. */
export function tokenLabel(ex: Example, j: number): string {
  return ex.tokens[j];
}
