// Small dense linear algebra on number[][]. Pure; no DOM.

import type { Matrix, Vector } from "./types";

export function matmul(A: Matrix, B: Matrix): Matrix {
  const n = A.length;
  const k = B.length;
  const m = B[0].length;
  const C: Matrix = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let i = 0; i < n; i++) {
    const a = A[i];
    const c = C[i];
    for (let p = 0; p < k; p++) {
      const aip = a[p];
      const b = B[p];
      for (let j = 0; j < m; j++) c[j] += aip * b[j];
    }
  }
  return C;
}

/** x @ W for a row vector x. */
export function vecmat(x: Vector, W: Matrix): Vector {
  const m = W[0].length;
  const out = new Array<number>(m).fill(0);
  for (let p = 0; p < x.length; p++) {
    const xp = x[p];
    const w = W[p];
    for (let j = 0; j < m; j++) out[j] += xp * w[j];
  }
  return out;
}

export function transpose(A: Matrix): Matrix {
  return A[0].map((_, j) => A.map((row) => row[j]));
}

export function dot(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function scale(A: Matrix, s: number): Matrix {
  return A.map((row) => row.map((v) => v * s));
}

/** Numerically stable softmax (subtracts the max). */
export function softmax(x: Vector): Vector {
  let max = -Infinity;
  for (const v of x) if (v > max) max = v;
  const e = x.map((v) => Math.exp(v - max));
  let sum = 0;
  for (const v of e) sum += v;
  return e.map((v) => v / sum);
}

export function softmaxRows(A: Matrix): Matrix {
  return A.map(softmax);
}

/** sum_j w_j * rows_j: a weighted sum of rows. */
export function weightedRows(w: Vector, rows: Matrix): Vector {
  const m = rows[0].length;
  const out = new Array<number>(m).fill(0);
  for (let j = 0; j < rows.length; j++) {
    const wj = w[j];
    const r = rows[j];
    for (let c = 0; c < m; c++) out[c] += wj * r[c];
  }
  return out;
}

export function zeros(n: number, m: number): Matrix {
  return Array.from({ length: n }, () => new Array<number>(m).fill(0));
}

export function clone(A: Matrix): Matrix {
  return A.map((row) => row.slice());
}
