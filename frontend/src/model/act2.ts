// Act 2's pipeline for the target's query, with the two things a student can
// change: one break-the-math toggle at a time, and a dragged score for one key.
//
// The order is the formula's: scores S_t = q_t·k_j, then the scale (unless
// broken), then a dragged score replaces one logit, then the softmax (unless
// broken), then the weights mix the value rows (or the keys, when broken).
// With no break and no drag this is exactly attentionTrace's target row, and
// with a break and no drag exactly breakTrace (tests/act2.test.ts).

import { attentionTrace, readout, type AttentionTrace } from "./attention";
import { softmax, weightedRows } from "./linalg";
import type { AttentionParams, Break, Matrix, Vector } from "./types";

export interface ScoreOverride {
  key: number; // the token whose score was dragged
  value: number; // the logit it now feeds the softmax
}

export interface PipelineTrace {
  full: AttentionTrace; // every row, unbroken and undragged: Q, K, V, S for the views
  scores: Vector; // S_t, unscaled
  logits: Vector; // what reaches the softmax (or, broken, the weights themselves)
  weights: Vector; // what multiplies the rows; sums to 1 unless the softmax is removed
  rows: Matrix; // V, or K when broken
  z: Vector;
  logitsOut: Vector; // the readout's logits
  probs: Vector;
}

export function pipeline(params: AttentionParams, X: Matrix, t: number, brk: Break | null, drag: ScoreOverride | null): PipelineTrace {
  const full = attentionTrace(params, X, t);
  const scores = full.S[t];
  const logits = (brk === "no_scale" ? scores : full.S_scaled[t]).slice();
  if (drag) logits[drag.key] = drag.value;
  const weights = brk === "no_softmax" ? logits.slice() : softmax(logits);
  const rows = brk === "k_for_v" ? full.K : full.V;
  const z = weightedRows(weights, rows);
  const { logits: logitsOut, probs } = readout(params.readout, X[t], z);
  return { full, scores, logits, weights, rows, z, logitsOut, probs };
}
