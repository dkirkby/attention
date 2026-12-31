// Act 3's promises (PLAN.md §9): Next example changes X, Q, K, V and α and
// leaves W deep-equal; Shuffle permutes α and Z exactly and leaves the
// prediction unchanged; Step lowers the loss; provenance reads as nnintro's.
import { describe, expect, it } from "vitest";
import {
  derangement,
  describeProvenance,
  edit,
  loss,
  params,
  pretrained,
  random,
  restore,
  retouch,
  scaleMatrix,
  shuffleProof,
  takeStep,
} from "../src/model/act3";
import { attentionTrace } from "../src/model/attention";
import { domains } from "./load";

const cases = domains.map((d) => [d.id, d] as const);

describe("Act 3", () => {
  it.each(cases)("%s: next example recomputes everything but W", (_, dom) => {
    const w = random(dom);
    const W0 = JSON.stringify(w.W);
    const p = params(dom, w);
    // every press of the button, wrapping round: two neighbours that shared a sentence
    // would leave X, Q, K and V as they were
    dom.examples.forEach((ex, i) => {
      const next = dom.examples[(i + 1) % dom.examples.length];
      const a = attentionTrace(p, ex.X, ex.target);
      const b = attentionTrace(p, next.X, next.target);
      expect(next.X, `${ex.id} -> ${next.id}`).not.toEqual(ex.X);
      for (const k of ["Q", "K", "V", "alpha"] as const) expect(b[k]).not.toEqual(a[k]);
    });
    expect(JSON.stringify(w.W)).toBe(W0);
  });

  it.each(cases)("%s: shuffle permutes alpha and z exactly; the prediction holds", (_, dom) => {
    for (const [e, ex] of dom.examples.entries()) {
      const perm = derangement(dom.n, 7 + e);
      expect(perm.every((v, i) => v !== i)).toBe(true);
      expect([...perm].sort((x, y) => x - y)).toEqual(perm.map((_, i) => i));
      const pr = shuffleProof(dom.params.attention, ex.X, ex.target, perm);
      expect(pr.alphaDiff).toBeLessThan(1e-12);
      expect(pr.zDiff).toBeLessThan(1e-12);
      pr.probsShuffled.forEach((v, c) => expect(v).toBeCloseTo(pr.probs[c], 12));
    }
  });

  it.each(cases)("%s: a step from random weights lowers the batch loss at every stop", (_, dom) => {
    const w = random(dom);
    for (const lr of dom.step.lr) {
      const r = takeStep(dom, w, lr);
      expect(r.before).toBeCloseTo(loss(dom, w), 12);
      expect(r.after).toBeLessThan(r.before);
      expect(r.after).toBeCloseTo(loss(dom, r.next), 12);
    }
  });

  it.each(cases)("%s: W_Q ×0 makes attention a uniform average; a step from there lowers the loss", (_, dom) => {
    const w = scaleMatrix(pretrained(dom), "W_Q", 0);
    expect(w.W.W_Q.flat().every((v) => Object.is(v, 0))).toBe(true);
    expect(describeProvenance(w.prov)).toBe("Modified from Pre-trained (1 edit)");
    for (const ex of dom.examples) {
      const tr = attentionTrace(params(dom, w), ex.X, ex.target);
      for (const a of tr.alpha[ex.target]) expect(a).toBe(1 / dom.n);
    }
    const r = takeStep(dom, w, dom.step.lr[1]);
    expect(r.after).toBeLessThan(r.before);
  });

  it.each(cases)("%s: W_Q ×2 doubles every score and leaves the other matrices alone", (_, dom) => {
    const w0 = pretrained(dom);
    const w = scaleMatrix(w0, "W_Q", 2);
    expect(w.W.W_K).toEqual(w0.W.W_K);
    expect(w.W.W_V).toEqual(w0.W.W_V);
    const ex = dom.examples[0];
    const a = attentionTrace(params(dom, w0), ex.X, ex.target);
    const b = attentionTrace(params(dom, w), ex.X, ex.target);
    b.S.flat().forEach((v, i) => expect(v).toBeCloseTo(2 * a.S.flat()[i], 12));
    expect(dom.params.attention.W_Q).toEqual(w0.W.W_Q); // the snapshot is untouched
  });

  it("provenance counts edits and steps, and Restore returns to the start", () => {
    const dom = domains[0];
    let w = random(dom);
    expect(describeProvenance(w.prov)).toBe(`Random, seed ${dom.random.seed}`);
    w = edit(w, "W_Q", 0, 0, 1.5);
    w = retouch(w, "W_Q", 0, 0, 1.25);
    w = edit(w, "W_K", 1, 1, -0.5);
    expect(describeProvenance(w.prov)).toBe(`Modified from Random, seed ${dom.random.seed} (2 edits)`);
    w = takeStep(dom, w, dom.step.lr[0]).next;
    w = takeStep(dom, w, dom.step.lr[1]).next;
    expect(describeProvenance(w.prov)).toBe(`Modified from Random, seed ${dom.random.seed} (2 edits), then 2 gradient steps`);
    const after = edit(w, "W_V", 0, 0, 0.5);
    expect(describeProvenance(after.prov)).toBe(`Modified from Random, seed ${dom.random.seed} (2 edits), then 2 gradient steps, then 1 edit`);
    const back = restore(w);
    expect(back.W).toEqual(random(dom).W);
    expect(describeProvenance(back.prov)).toBe(`Random, seed ${dom.random.seed}`);
    expect(describeProvenance(pretrained(dom).prov)).toBe("Pre-trained");
    // editing never touches the snapshot
    expect(dom.random.W_Q[0][0]).not.toBe(1.25);
  });
});
