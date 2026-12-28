// The forward pass: the source of mathematical truth for every view.
//
// For target token t every mode computes z_t = sum_j alpha_tj V_j, V = X W_V,
// and the readout classifies [x_t, z_t] (PLAN.md section 3.2). The modes differ
// only in alpha. Mirrors src/attention/model.py and export.py's traces; the
// golden fixtures hold the two together.

import { dot, matmul, scale, softmax, softmaxRows, transpose, vecmat, weightedRows } from "./linalg";
import type { AttentionParams, Break, Domain, Matrix, Mode, ModeParams, Readout, Vector } from "./types";

export interface ReadoutResult {
  logits: Vector;
  probs: Vector;
}

export function readout(r: Readout, xt: Vector, z: Vector): ReadoutResult {
  const pre = vecmat([...xt, ...z], r.W1).map((v, j) => v + r.b1[j]);
  const h = pre.map((v) => (v > 0 ? v : 0));
  const logits = vecmat(h, r.W2).map((v, c) => v + r.b2[c]);
  return { logits, probs: softmax(logits) };
}

/** The target row of alpha for the three modes that are not attention. */
export function fixedAlpha(dom: Domain, mode: Exclude<Mode, "attention">, params: ModeParams, t: number): Vector {
  const n = dom.n;
  if (mode === "alone") return Array.from({ length: n }, (_, j) => (j === t ? 1 : 0));
  if (mode === "uniform") return new Array<number>(n).fill(1 / n);
  // local: learned logits per offset, softmax over the offsets that land inside.
  const idx = dom.local.neighbours[t];
  const logits = params.offset_logits!;
  const valid = idx.map((j) => j >= 0);
  const w = softmax(logits.map((v, k) => (valid[k] ? v : -Infinity)));
  const alpha = new Array<number>(n).fill(0);
  idx.forEach((j, k) => {
    if (j >= 0) alpha[j] += w[k];
  });
  return alpha;
}

export interface ModeTrace extends ReadoutResult {
  alpha: Vector; // target row
  V: Matrix;
  z: Vector;
}

export function modeTrace(dom: Domain, mode: Exclude<Mode, "attention">, params: ModeParams, X: Matrix, t: number): ModeTrace {
  const alpha = fixedAlpha(dom, mode, params, t);
  const V = matmul(X, params.W_V);
  const z = weightedRows(alpha, V);
  return { alpha, V, z, ...readout(params.readout, X[t], z) };
}

export interface BreakTrace extends ReadoutResult {
  weights: Vector; // what multiplies the value rows (not a distribution for no_softmax)
  z: Vector;
}

export interface AttentionTrace extends ReadoutResult {
  Q: Matrix;
  K: Matrix;
  V: Matrix;
  S: Matrix; // Q K^T
  S_scaled: Matrix; // S / sqrt(d_k)
  alpha: Matrix; // softmax of every row
  Z: Matrix; // alpha V, every row
}

/** The full Act 2 trace: every row, so the views can show any token's query. */
export function attentionTrace(params: AttentionParams, X: Matrix, t: number): AttentionTrace {
  const Q = matmul(X, params.W_Q);
  const K = matmul(X, params.W_K);
  const V = matmul(X, params.W_V);
  const dk = params.W_Q[0].length;
  const S = matmul(Q, transpose(K));
  const S_scaled = scale(S, 1 / Math.sqrt(dk));
  const alpha = softmaxRows(S_scaled);
  const Z = matmul(alpha, V);
  return { Q, K, V, S, S_scaled, alpha, Z, ...readout(params.readout, X[t], Z[t]) };
}

/**
 * Act 2's "break the math" toggles, applied to the target row:
 * - no_softmax: the scaled scores themselves weight the values
 * - no_scale:   softmax of the unscaled scores
 * - k_for_v:    the keys stand in for the values
 */
export function breakTrace(params: AttentionParams, tr: AttentionTrace, X: Matrix, t: number, which: Break): BreakTrace {
  let weights: Vector;
  let rows: Matrix;
  if (which === "no_softmax") [weights, rows] = [tr.S_scaled[t], tr.V];
  else if (which === "no_scale") [weights, rows] = [softmax(tr.S[t]), tr.V];
  else [weights, rows] = [tr.alpha[t], tr.K];
  const z = weightedRows(weights, rows);
  return { weights, z, ...readout(params.readout, X[t], z) };
}

/** Mean cross-entropy of the attention model on a batch. */
export function batchLoss(params: AttentionParams, X: Matrix[], t: number[], y: number[]): number {
  let total = 0;
  for (let b = 0; b < X.length; b++) {
    const tb = t[b];
    const Q = vecmat(X[b][tb], params.W_Q);
    const K = matmul(X[b], params.W_K);
    const s = K.map((k) => dot(k, Q) / Math.sqrt(Q.length));
    const z = weightedRows(softmax(s), matmul(X[b], params.W_V));
    const { logits } = readout(params.readout, X[b][tb], z);
    let max = -Infinity;
    for (const v of logits) if (v > max) max = v;
    let lse = 0;
    for (const v of logits) lse += Math.exp(v - max);
    total += max + Math.log(lse) - logits[y[b]];
  }
  return total / X.length;
}
