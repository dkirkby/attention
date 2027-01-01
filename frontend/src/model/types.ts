// The TypeScript mirror of the snapshot (README "Snapshot schema"; written by
// src/attention/export.py). Change both or neither.
//
// Matrices are row-major number[][] and use the x @ W convention: W_Q, W_K and
// W_V are [d][d_k]; the readout's W1 is [d + d_v][hidden], W2 [hidden][classes].

export type Vector = number[];
export type Matrix = number[][];

export const MODES = ["alone", "uniform", "local", "attention"] as const;
export type Mode = (typeof MODES)[number];

export const BREAKS = ["no_softmax", "no_scale", "k_for_v"] as const;
export type Break = (typeof BREAKS)[number];

export interface Readout {
  W1: Matrix;
  b1: Vector;
  W2: Matrix;
  b2: Vector;
}

export interface ModeParams {
  W_V: Matrix;
  readout: Readout;
  W_Q?: Matrix; // attention only
  W_K?: Matrix; // attention only
  offset_logits?: Vector; // local only
}

export interface AttentionParams extends ModeParams {
  W_Q: Matrix;
  W_K: Matrix;
}

/** The three matrices Act 3 edits and steps. */
export interface AttentionWeights {
  W_Q: Matrix;
  W_K: Matrix;
  W_V: Matrix;
}

/** One question about an example: classify this token. */
export interface Target {
  target: number;
  label: number;
  evidence: number[]; // where the deciding context is (for display after the fact)
}

export interface Example extends Target {
  id: string;
  X: Matrix; // [n][d]
  tokens: string[];
  others: Target[]; // the other tokens that could be the target (see model/target.ts)
  token_kind?: string[]; // image and audio: what each token holds ("star", "clarinet F4", "echo of F4")
  payload?: Record<string, unknown>; // text: { written }, false for the one random sentence
}

export interface StepBatch {
  X: Matrix[]; // [B][n][d]
  t: number[];
  y: number[];
  lr: number[];
}

export interface Domain {
  schema_version: number;
  id: "audio" | "image" | "text";
  candidate: string;
  title: string;
  summary: string;
  kind: string;
  d: number;
  d_k: number;
  d_v: number;
  n: number;
  layout: "seq" | "grid";
  shape: number[];
  classes: string[];
  chance: number;
  local: { radius: number; neighbours: number[][] };
  test_acc: Record<Mode, number>;
  // evidence, per class: share of test examples where the deciding tokens get more than
  // half of the weight the target puts on other tokens (Stage 0's findability test)
  stage0: { margin: number; evidence: number[]; modes: Record<Mode, { mean: number; std: number }> };
  params: { alone: ModeParams; uniform: ModeParams; local: ModeParams; attention: AttentionParams };
  random: AttentionWeights & { seed: number };
  examples: Example[];
  step: StepBatch;
  display?: { stretch: number };
}

export interface Manifest {
  schema_version: number;
  torch: string;
  domains: Domain["id"][];
  files: Record<string, string>; // path -> SHA-256
}
