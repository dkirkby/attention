// Act 2's pipeline: the same numbers as the traces the goldens check, and a
// dragged score behaves as the card says.
import { describe, expect, it } from "vitest";
import { pipeline } from "../src/model/act2";
import { attentionTrace, breakTrace } from "../src/model/attention";
import { BREAKS } from "../src/model/types";
import { domains } from "./load";

const cases = domains.map((d) => [d.id, d] as const);

describe("Act 2 pipeline", () => {
  it.each(cases)("%s: unbroken, undragged = the attention trace's target row", (_, dom) => {
    for (const ex of dom.examples) {
      const tr = attentionTrace(dom.params.attention, ex.X, ex.target);
      const p = pipeline(dom.params.attention, ex.X, ex.target, null, null);
      p.weights.forEach((w, j) => expect(w).toBe(tr.alpha[ex.target][j]));
      p.z.forEach((v, c) => expect(v).toBeCloseTo(tr.Z[ex.target][c], 12));
      p.probs.forEach((v, c) => expect(v).toBeCloseTo(tr.probs[c], 12));
    }
  });

  it.each(cases)("%s: each break = breakTrace", (_, dom) => {
    for (const ex of dom.examples) {
      const tr = attentionTrace(dom.params.attention, ex.X, ex.target);
      for (const b of BREAKS) {
        const want = breakTrace(dom.params.attention, tr, ex.X, ex.target, b);
        const p = pipeline(dom.params.attention, ex.X, ex.target, b, null);
        p.weights.forEach((w, j) => expect(w).toBeCloseTo(want.weights[j], 12));
        p.probs.forEach((v, c) => expect(v).toBeCloseTo(want.probs[c], 12));
      }
    }
  });

  it.each(cases)("%s: a dragged score keeps the weights summing to 1 and moves its own weight with it", (_, dom) => {
    const ex = dom.examples[0];
    const base = pipeline(dom.params.attention, ex.X, ex.target, null, null);
    const j = (ex.target + 1) % dom.n;
    const up = pipeline(dom.params.attention, ex.X, ex.target, null, { key: j, value: base.logits[j] + 3 });
    const down = pipeline(dom.params.attention, ex.X, ex.target, null, { key: j, value: base.logits[j] - 3 });
    for (const p of [up, down]) expect(p.weights.reduce((s, w) => s + w, 0)).toBeCloseTo(1, 12);
    expect(up.weights[j]).toBeGreaterThan(base.weights[j]);
    expect(down.weights[j]).toBeLessThan(base.weights[j]);
    // every other weight keeps its ratio to the others
    const k = (j + 1) % dom.n === j ? (j + 2) % dom.n : (j + 1) % dom.n;
    const m = (k + 1) % dom.n === j ? (k + 2) % dom.n : (k + 1) % dom.n;
    expect(up.weights[k] / up.weights[m]).toBeCloseTo(base.weights[k] / base.weights[m], 10);
  });
});
