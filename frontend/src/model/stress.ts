// Act 2's scaling stress test: RANDOM vectors, not the trained model (which has
// d_k = 2, where scaling barely matters). One query and n keys with standard
// normal entries in d_k dimensions; their dot products have variance d_k, so
// without the 1/sqrt(d_k) the softmax saturates as d_k grows.

import { softmax } from "./linalg";
import { normals } from "./prng";

export const STRESS_SEED = 2026;
export const STRESS_TOKENS = 12;
export const DK_STOPS = [2, 4, 8, 16, 32, 64, 128, 256, 512];

export interface StressResult {
  dk: number;
  scaled: boolean;
  scores: number[]; // the logits fed to the softmax
  weights: number[];
  maxWeight: number;
  entropyBits: number; // log2(n) is uniform, 0 is one-hot
}

export function stress(dk: number, scaled: boolean, n = STRESS_TOKENS, seed = STRESS_SEED): StressResult {
  // One fixed draw per d_k, so toggling the scaling changes nothing else.
  const z = normals(seed + dk, dk * (n + 1));
  const q = z.slice(0, dk);
  const s = 1 / (scaled ? Math.sqrt(dk) : 1);
  const scores = Array.from({ length: n }, (_, j) => {
    let acc = 0;
    for (let c = 0; c < dk; c++) acc += q[c] * z[dk * (j + 1) + c];
    return acc * s;
  });
  const weights = softmax(scores);
  const entropyBits = -weights.reduce((h, w) => h + (w > 0 ? w * Math.log2(w) : 0), 0);
  return { dk, scaled, scores, weights, maxWeight: Math.max(...weights), entropyBits };
}

export const STRESS_TRIALS = 64;

export interface StressSummary {
  dk: number;
  scaled: boolean;
  medianMaxWeight: number;
  meanEntropyBits: number;
}

/**
 * The same experiment over STRESS_TRIALS independent draws. One draw is not
 * enough to show: at d_k = 512 unscaled, about 3 in 10 single draws keep the
 * top weight below 0.99 because the two largest scores happen to be close
 * (notes/stage1.md). The median and the mean entropy are what the view plots.
 */
export function stressSummary(dk: number, scaled: boolean, trials = STRESS_TRIALS, n = STRESS_TOKENS): StressSummary {
  const runs = Array.from({ length: trials }, (_, k) => stress(dk, scaled, n, STRESS_SEED + 100003 * (k + 1)));
  const maxes = runs.map((r) => r.maxWeight).sort((a, b) => a - b);
  const mid = maxes.length >> 1;
  const medianMaxWeight = maxes.length % 2 ? maxes[mid] : (maxes[mid - 1] + maxes[mid]) / 2;
  const meanEntropyBits = runs.reduce((h, r) => h + r.entropyBits, 0) / trials;
  return { dk, scaled, medianMaxWeight, meanEntropyBits };
}
