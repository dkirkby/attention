// The analytic gradient against centred finite differences: independent of
// PyTorch, so a shared mistake in both derivations would still show.
import { describe, expect, it } from "vitest";
import { batchLoss } from "../src/model/attention";
import { gradient, step } from "../src/model/gradient";
import type { AttentionParams } from "../src/model/types";
import { domains } from "./load";

describe.each(domains.map((d) => [d.id, d] as const))("%s", (_, dom) => {
  const params: AttentionParams = { ...dom.params.attention, W_Q: dom.random.W_Q, W_K: dom.random.W_K, W_V: dom.random.W_V };
  const batch = { X: dom.step.X.slice(0, 32), t: dom.step.t.slice(0, 32), y: dom.step.y.slice(0, 32) };
  const g = gradient(params, batch);

  it("matches centred finite differences", () => {
    const h = 1e-6;
    for (const name of ["W_Q", "W_K", "W_V"] as const) {
      const W = params[name];
      for (let i = 0; i < W.length; i += 3) {
        for (let j = 0; j < W[0].length; j++) {
          const bump = (s: number) => {
            const Wp = W.map((r) => r.slice());
            Wp[i][j] += s * h;
            return batchLoss({ ...params, [name]: Wp }, batch.X, batch.t, batch.y);
          };
          const fd = (bump(1) - bump(-1)) / (2 * h);
          expect(Math.abs(fd - g[name][i][j])).toBeLessThan(1e-6 * (1 + Math.abs(fd)));
        }
      }
    }
  });

  it("a step at the smallest learning rate lowers the loss and changes no input", () => {
    const X0 = JSON.stringify(batch.X);
    const W0 = JSON.stringify(params);
    const next = step(params, g, dom.step.lr[0]);
    expect(batchLoss({ ...params, ...next }, batch.X, batch.t, batch.y)).toBeLessThan(g.loss);
    expect(JSON.stringify(batch.X)).toBe(X0);
    expect(JSON.stringify(params)).toBe(W0);
  });
});
