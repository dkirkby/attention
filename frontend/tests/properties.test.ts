// The properties PLAN.md section 9 promises, beyond agreement with PyTorch.
import { describe, expect, it } from "vitest";
import { attentionTrace, breakTrace, modeTrace } from "../src/model/attention";
import { DK_STOPS, stress, stressSummary } from "../src/model/stress";
import { BREAKS } from "../src/model/types";
import { domains } from "./load";

describe("shuffle: attention alone ignores token order", () => {
  it.each(domains.map((d) => [d.id, d] as const))("%s", (_, dom) => {
    const ex = dom.examples[0];
    const n = dom.n;
    // A fixed derangement-ish permutation: new position i holds old token perm[i].
    const perm = Array.from({ length: n }, (_, i) => (i * 5 + 3) % n);
    const where = perm.indexOf(ex.target);
    const Xp = perm.map((j) => ex.X[j]);
    const a = attentionTrace(dom.params.attention, ex.X, ex.target);
    const b = attentionTrace(dom.params.attention, Xp, where);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) expect(b.alpha[i][j]).toBeCloseTo(a.alpha[perm[i]][perm[j]], 12);
      b.Z[i].forEach((v, c) => expect(v).toBeCloseTo(a.Z[perm[i]][c], 12));
    }
    b.probs.forEach((p, c) => expect(p).toBeCloseTo(a.probs[c], 12));
  });
});

describe("no non-finite value anywhere", () => {
  it.each(domains.map((d) => [d.id, d] as const))("%s: every example, mode and break", (_, dom) => {
    const all: number[] = [];
    for (const ex of dom.examples) {
      for (const mode of ["alone", "uniform", "local"] as const) {
        const tr = modeTrace(dom, mode, dom.params[mode], ex.X, ex.target);
        all.push(...tr.alpha, ...tr.z, ...tr.probs, ...tr.logits);
      }
      for (const params of [dom.params.attention, { ...dom.params.attention, ...dom.random }]) {
        const tr = attentionTrace(params, ex.X, ex.target);
        all.push(...tr.S.flat(), ...tr.alpha.flat(), ...tr.Z.flat(), ...tr.probs);
        for (const b of BREAKS) all.push(...Object.values(breakTrace(params, tr, ex.X, ex.target, b)).flat());
      }
    }
    expect(all.every(Number.isFinite)).toBe(true);
  });
});

describe("computing a trace never mutates the snapshot", () => {
  it("leaves params and X untouched", () => {
    const dom = domains[0];
    const before = JSON.stringify([dom.params, dom.examples]);
    for (const ex of dom.examples) attentionTrace(dom.params.attention, ex.X, ex.target);
    expect(JSON.stringify([dom.params, dom.examples])).toBe(before);
  });
});

describe("scaling stress test (random vectors)", () => {
  it("without scaling, d_k = 512 saturates the softmax (median over the draws)", () => {
    const s = stressSummary(512, false);
    expect(s.medianMaxWeight).toBeGreaterThan(0.99);
    expect(s.meanEntropyBits).toBeLessThan(0.5);
  });
  it("without scaling, entropy falls steadily as d_k grows", () => {
    const h = DK_STOPS.map((dk) => stressSummary(dk, false).meanEntropyBits);
    h.slice(1).forEach((v, i) => expect(v).toBeLessThan(h[i]));
  });
  it("with scaling, entropy stays high at every d_k", () => {
    for (const dk of DK_STOPS) expect(stressSummary(dk, true).meanEntropyBits).toBeGreaterThan(2.5);
  });
  it("is deterministic and the toggle changes only the scaling", () => {
    expect(stress(64, true)).toEqual(stress(64, true));
    const a = stress(64, true).scores;
    const b = stress(64, false).scores;
    a.forEach((v, j) => expect(b[j]).toBeCloseTo(v * 8, 10));
  });
});
