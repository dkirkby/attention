// Act 3's state and proofs, as pure functions (PLAN.md §5.4).
//
// Each domain has its own working W_Q, W_K, W_V, kept for the session: a
// domain switch loads that domain's own weights, because the shared thing is
// the formula, not the weights. Provenance follows ../nnintro: where the
// weights came from, then how many edits or gradient steps since.

import { attentionTrace, batchLoss } from "./attention";
import { gradient, step } from "./gradient";
import { mulberry32 } from "./prng";
import type { AttentionParams, AttentionWeights, Domain, Matrix, Vector } from "./types";

export type Provenance =
  | { kind: "pretrained" }
  | { kind: "random"; seed: number }
  | { kind: "modified"; from: Provenance; edits: number }
  // Counted, not labeled with the learning rate: the rate is a control and can
  // change between steps (as in ../nnintro).
  | { kind: "stepped"; from: Provenance; steps: number };

export function describeProvenance(p: Provenance): string {
  switch (p.kind) {
    case "pretrained":
      return "Pre-trained";
    case "random":
      return `Random, seed ${p.seed}`;
    case "modified": {
      const edits = p.edits === 1 ? "1 edit" : `${p.edits} edits`;
      // after steps, a chain reads better forwards: "Random, seed 7, then 2 gradient steps, then 1 edit"
      return p.from.kind === "stepped" ? `${describeProvenance(p.from)}, then ${edits}` : `Modified from ${describeProvenance(p.from)} (${edits})`;
    }
    case "stepped":
      return `${describeProvenance(p.from)}, then ${p.steps === 1 ? "1 gradient step" : `${p.steps} gradient steps`}`;
  }
}

export interface Weights {
  W: AttentionWeights;
  prov: Provenance;
  origin: { W: AttentionWeights; prov: Provenance }; // what Restore returns to
}

export const MATRICES = ["W_Q", "W_K", "W_V"] as const;
export type MatrixName = (typeof MATRICES)[number];

const copy = (W: AttentionWeights): AttentionWeights => ({
  W_Q: W.W_Q.map((r) => r.slice()),
  W_K: W.W_K.map((r) => r.slice()),
  W_V: W.W_V.map((r) => r.slice()),
});

function start(W: AttentionWeights, prov: Provenance): Weights {
  return { W: copy(W), prov, origin: { W: copy(W), prov } };
}

export function pretrained(dom: Domain): Weights {
  const { W_Q, W_K, W_V } = dom.params.attention;
  return start({ W_Q, W_K, W_V }, { kind: "pretrained" });
}

export function random(dom: Domain): Weights {
  const { W_Q, W_K, W_V, seed } = dom.random;
  return start({ W_Q, W_K, W_V }, { kind: "random", seed });
}

export function restore(w: Weights): Weights {
  return start(w.origin.W, w.origin.prov);
}

/** One cell set to a value; consecutive edits count up in one "modified" clause. */
export function edit(w: Weights, m: MatrixName, i: number, j: number, value: number): Weights {
  const W = copy(w.W);
  W[m][i][j] = value;
  const prov: Provenance = w.prov.kind === "modified" ? { ...w.prov, edits: w.prov.edits + 1 } : { kind: "modified", from: w.prov, edits: 1 };
  return { W, prov, origin: w.origin };
}

/**
 * A whole matrix multiplied by a factor, counted as one edit: ×0 makes every
 * query (or key) zero, so every score is 0 and α is uniform; ×2 doubles every
 * score, sharpening α as removing the √d_k would.
 */
export function scaleMatrix(w: Weights, m: MatrixName, factor: number): Weights {
  const W = copy(w.W);
  W[m] = W[m].map((row) => row.map((v) => v * factor + 0)); // + 0: no -0 from ×0
  const prov: Provenance = w.prov.kind === "modified" ? { ...w.prov, edits: w.prov.edits + 1 } : { kind: "modified", from: w.prov, edits: 1 };
  return { W, prov, origin: w.origin };
}

/**
 * The same cell dragged again: replaces the value without counting another
 * edit, so a slider drag is one edit, not one per pixel.
 */
export function retouch(w: Weights, m: MatrixName, i: number, j: number, value: number): Weights {
  const W = copy(w.W);
  W[m][i][j] = value;
  return { ...w, W };
}

export function params(dom: Domain, w: Weights): AttentionParams {
  return { ...dom.params.attention, ...w.W };
}

export interface StepResult {
  next: Weights;
  before: number;
  after: number;
}

/** One full-batch gradient step on the domain's step batch, readout fixed. */
export function takeStep(dom: Domain, w: Weights, lr: number): StepResult {
  const g = gradient(params(dom, w), dom.step);
  const W = step(w.W, g, lr);
  const prov: Provenance = w.prov.kind === "stepped" ? { ...w.prov, steps: w.prov.steps + 1 } : { kind: "stepped", from: w.prov, steps: 1 };
  const after = batchLoss({ ...dom.params.attention, ...W }, dom.step.X, dom.step.t, dom.step.y);
  return { next: { W, prov, origin: w.origin }, before: g.loss, after };
}

export function loss(dom: Domain, w: Weights): number {
  return batchLoss(params(dom, w), dom.step.X, dom.step.t, dom.step.y);
}

/** A seeded shuffle that moves every token when n > 1 (a derangement). */
export function derangement(n: number, seed: number): number[] {
  const rand = mulberry32(seed);
  for (;;) {
    const p = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [p[i], p[j]] = [p[j], p[i]];
    }
    if (n < 2 || p.every((v, i) => v !== i)) return p;
  }
}

export interface ShuffleProof {
  perm: number[]; // new position i holds old token perm[i]
  where: number; // the target's new position
  alpha: Vector; // the target's weights, original order
  alphaShuffled: Vector; // the target's weights, shuffled order
  zDiff: number; // max |z_t(shuffled) - z_t(original)|
  alphaDiff: number; // max |alphaShuffled[i] - alpha[perm[i]]|
  probs: Vector;
  probsShuffled: Vector;
}

export function shuffleProof(p: AttentionParams, X: Matrix, t: number, perm: number[]): ShuffleProof {
  const where = perm.indexOf(t);
  const a = attentionTrace(p, X, t);
  const b = attentionTrace(p, perm.map((j) => X[j]), where);
  const alpha = a.alpha[t];
  const alphaShuffled = b.alpha[where];
  const alphaDiff = Math.max(...alphaShuffled.map((v, i) => Math.abs(v - alpha[perm[i]])));
  const zDiff = Math.max(...b.Z[where].map((v, c) => Math.abs(v - a.Z[t][c])));
  return { perm, where, alpha, alphaShuffled, zDiff, alphaDiff, probs: a.probs, probsShuffled: b.probs };
}
