// Act 1's numbers: each mode's weights onto the target and its prediction,
// against the PyTorch goldens.
import { describe, expect, it } from "vitest";
import { argmax, evidenceWeight, targetContext, topTokens } from "../src/model/context";
import { MODES } from "../src/model/types";
import { domains, goldens, mismatches } from "./load";

describe.each(domains.map((d) => [d.id, d] as const))("%s", (id, dom) => {
  const gold = goldens[id];

  it("every mode's alpha row and probabilities match the goldens", () => {
    dom.examples.forEach((ex, i) => {
      for (const mode of MODES) {
        const c = targetContext(dom, mode, ex);
        const g = gold.examples[i].modes[mode];
        const alpha = mode === "attention" ? g.alpha[ex.target] : g.alpha;
        expect(mismatches(c.alpha, alpha, 1e-9, `${ex.id} ${mode} alpha`)).toEqual([]);
        expect(mismatches(c.probs, g.probs, 1e-9, `${ex.id} ${mode} probs`)).toEqual([]);
        expect(c.pred).toBe(argmax(g.probs));
        expect(c.alpha.reduce((s, a) => s + a, 0)).toBeCloseTo(1, 12);
      }
    });
  });

  it("alone puts all weight on the target; local only on its neighbours", () => {
    for (const ex of dom.examples) {
      expect(targetContext(dom, "alone", ex).alpha[ex.target]).toBe(1);
      const nbrs = new Set(dom.local.neighbours[ex.target].filter((j) => j >= 0));
      targetContext(dom, "local", ex).alpha.forEach((a, j) => {
        if (!nbrs.has(j)) expect(a).toBe(0);
      });
    }
  });

  it("attention looks at the deciding tokens, as often as Stage 0 says", () => {
    // The gate's findability test, recorded in the snapshot: per class, the share of test
    // examples whose deciding tokens get more than half of the weight off the target.
    expect(dom.stage0.evidence).toHaveLength(dom.classes.length);
    for (const rate of dom.stage0.evidence) expect(rate).toBeGreaterThanOrEqual(0.8);
    // The display examples agree, up to the misses that rate allows (text e7 is one, chosen for it).
    const hits = dom.examples.filter((ex) => {
      const a = targetContext(dom, "attention", ex).alpha;
      return evidenceWeight(a, ex) / (1 - a[ex.target]) > 0.5;
    }).length;
    expect(hits).toBeGreaterThanOrEqual(dom.examples.length - 2);
  });
});

describe("helpers", () => {
  it("topTokens sorts by weight, ties in token order", () => {
    expect(topTokens([0.1, 0.4, 0.1, 0.4], 3)).toEqual([1, 3, 0]);
  });
});
