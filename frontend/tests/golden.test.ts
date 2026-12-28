// The browser's forward pass and gradient against PyTorch, value for value.
import { describe, expect, it } from "vitest";
import { attentionTrace, breakTrace, batchLoss, modeTrace } from "../src/model/attention";
import { gradient, step } from "../src/model/gradient";
import { BREAKS, type AttentionParams } from "../src/model/types";
import { domains, goldens, mismatches } from "./load";

describe.each(domains.map((d) => [d.id, d] as const))("%s", (id, dom) => {
  const gold = goldens[id];

  it.each(dom.examples.map((ex, i) => [ex.id, i] as const))("example %s: every mode, every break", (_, i) => {
    const ex = dom.examples[i];
    const g = gold.examples[i].modes;
    for (const mode of ["alone", "uniform", "local"] as const) {
      expect(mismatches(modeTrace(dom, mode, dom.params[mode], ex.X, ex.target), g[mode], 1e-9, mode)).toEqual([]);
    }
    const tr = attentionTrace(dom.params.attention, ex.X, ex.target);
    const { breaks, ...attn } = g.attention;
    expect(mismatches(tr, attn, 1e-9, "attention")).toEqual([]);
    for (const b of BREAKS) {
      expect(mismatches(breakTrace(dom.params.attention, tr, ex.X, ex.target, b), breaks[b], 1e-9, b)).toEqual([]);
    }
  });

  it.each(["pretrained", "random"] as const)("gradient and one step from %s W", (start) => {
    const params: AttentionParams =
      start === "pretrained" ? dom.params.attention : { ...dom.params.attention, W_Q: dom.random.W_Q, W_K: dom.random.W_K, W_V: dom.random.W_V };
    const g = gradient(params, dom.step);
    const want = gold.step[start];
    expect(mismatches(g.loss, want.loss, 1e-9, "loss")).toEqual([]);
    expect(mismatches({ W_Q: g.W_Q, W_K: g.W_K, W_V: g.W_V }, want.grad, 1e-8, "grad")).toEqual([]);
    dom.step.lr.forEach((lr, k) => {
      const after = batchLoss({ ...params, ...step(params, g, lr) }, dom.step.X, dom.step.t, dom.step.y);
      expect(mismatches(after, want.after[k].loss, 1e-8, `after lr ${lr}`)).toEqual([]);
    });
  });
});
