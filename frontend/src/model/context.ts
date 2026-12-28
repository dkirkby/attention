// Act 1's question, for any of the four context modes: how much weight does
// each token get onto the target, and what does that mode's trained readout
// then predict? Every mode has its own trained W_V and readout (PLAN.md §3.2).

import { attentionTrace, modeTrace } from "./attention";
import type { Domain, Example, Mode, Vector } from "./types";

export interface TargetContext {
  alpha: Vector; // weights onto the target, sums to 1
  probs: Vector; // class probabilities from the mode's readout
  pred: number; // argmax of probs
}

export function targetContext(dom: Domain, mode: Mode, ex: Example): TargetContext {
  const t = ex.target;
  const { alpha, probs } =
    mode === "attention"
      ? (({ alpha, probs }) => ({ alpha: alpha[t], probs }))(attentionTrace(dom.params.attention, ex.X, t))
      : modeTrace(dom, mode, dom.params[mode], ex.X, t);
  return { alpha, probs, pred: argmax(probs) };
}

export function argmax(v: Vector): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/** The weight that lands on the example's deciding token(s). */
export function evidenceWeight(alpha: Vector, ex: Example): number {
  return ex.evidence.reduce((s, j) => s + alpha[j], 0);
}

/** Indices of the largest weights, descending; ties keep token order. */
export function topTokens(alpha: Vector, k: number): number[] {
  return alpha
    .map((a, j) => [a, j] as const)
    .sort((p, q) => q[0] - p[0] || p[1] - q[1])
    .slice(0, k)
    .map(([, j]) => j);
}
