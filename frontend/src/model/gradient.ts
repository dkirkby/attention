// Act 3's one gradient step: the analytic gradient of the mean batch
// cross-entropy with respect to W_Q, W_K and W_V, the readout held fixed.
//
// Per example, with target t:
//   q = x_t W_Q,  K = X W_K,  V = X W_V,  s = K q / sqrt(d_k),  a = softmax(s)
//   z = a V,  h = relu([x_t, z] W1 + b1),  p = softmax(h W2 + b2),  L = -log p_y
// Backward:
//   dlogits = p - onehot(y);  dh = W2 dlogits;  dpre = dh * [pre > 0]
//   dz = (W1 dpre)[d:];  dV_j = a_j dz;  da_j = V_j . dz
//   ds = a * (da - a . da);  dq = sum_j ds_j K_j / sqrt(d_k);  dK_j = ds_j q / sqrt(d_k)
//   dW_Q += x_t^T dq;  dW_K += X^T dK;  dW_V += X^T dV
// ReLU's kink takes derivative 0 at exactly 0, as torch does.

import { dot, matmul, softmax, vecmat, zeros } from "./linalg";
import type { AttentionParams, AttentionWeights, Matrix, StepBatch } from "./types";

export interface Gradient extends AttentionWeights {
  loss: number;
}

function addOuter(G: Matrix, x: number[], g: number[], w = 1): void {
  for (let i = 0; i < x.length; i++) {
    const xi = x[i] * w;
    if (xi === 0) continue;
    const row = G[i];
    for (let j = 0; j < g.length; j++) row[j] += xi * g[j];
  }
}

export function gradient(params: AttentionParams, batch: Pick<StepBatch, "X" | "t" | "y">): Gradient {
  const { W_Q, W_K, W_V, readout: r } = params;
  const d = W_Q.length;
  const dk = W_Q[0].length;
  const dv = W_V[0].length;
  const B = batch.X.length;
  const root = Math.sqrt(dk);
  const gQ = zeros(d, dk);
  const gK = zeros(d, dk);
  const gV = zeros(d, dv);
  let loss = 0;

  for (let b = 0; b < B; b++) {
    const X = batch.X[b];
    const t = batch.t[b];
    const xt = X[t];
    const q = vecmat(xt, W_Q);
    const K = matmul(X, W_K);
    const V = matmul(X, W_V);
    const a = softmax(K.map((k) => dot(k, q) / root));
    const z = new Array<number>(dv).fill(0);
    a.forEach((aj, j) => V[j].forEach((v, c) => (z[c] += aj * v)));

    const inp = [...xt, ...z];
    const pre = vecmat(inp, r.W1).map((v, j) => v + r.b1[j]);
    const h = pre.map((v) => (v > 0 ? v : 0));
    const logits = vecmat(h, r.W2).map((v, c) => v + r.b2[c]);
    const p = softmax(logits);
    loss -= Math.log(p[batch.y[b]]);

    const dlogits = p.map((v, c) => (v - (c === batch.y[b] ? 1 : 0)) / B);
    const dpre = r.W2.map((row, j) => (pre[j] > 0 ? dot(row, dlogits) : 0));
    const dz = new Array<number>(dv).fill(0);
    for (let c = 0; c < dv; c++) dz[c] = dot(r.W1[d + c], dpre);

    const da = V.map((v) => dot(v, dz));
    const ada = dot(a, da);
    const ds = a.map((aj, j) => aj * (da[j] - ada));
    const dq = new Array<number>(dk).fill(0);
    ds.forEach((dsj, j) => K[j].forEach((k, c) => (dq[c] += (dsj * k) / root)));

    addOuter(gQ, xt, dq);
    for (let j = 0; j < X.length; j++) {
      addOuter(gK, X[j], q, ds[j] / root);
      addOuter(gV, X[j], dz, a[j]);
    }
  }
  return { loss: loss / B, W_Q: gQ, W_K: gK, W_V: gV };
}

/** W - lr * grad, for each of the three matrices; never mutates its inputs. */
export function step(w: AttentionWeights, g: AttentionWeights, lr: number): AttentionWeights {
  const sub = (W: Matrix, G: Matrix) => W.map((row, i) => row.map((v, j) => v - lr * G[i][j]));
  return { W_Q: sub(w.W_Q, g.W_Q), W_K: sub(w.W_K, g.W_K), W_V: sub(w.W_V, g.W_V) };
}
