// WALKTHROUGH.md sends students to exact states by URL, and quotes numbers it
// says they will see. Both go stale in silence when an example, a control or the
// trained weights change. These tests notice, for everything the snapshot and
// model/ can settle. Prose is still the author's problem.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { pipeline } from "../src/model/act2";
import { loss, params, pretrained, random, scaleMatrix, takeStep, type Weights } from "../src/model/act3";
import { argmax, evidenceWeight, targetContext, topTokens } from "../src/model/context";
import { currentExample } from "../src/model/target";
import { DK_STOPS, stressSummary } from "../src/model/stress";
import type { Break, Domain, Mode } from "../src/model/types";
import { formatHash, parseHash, type Bounds, type DomainId } from "../src/state";
import { objects, TRUTH_LABEL, truthNote, type ImageExtras } from "../src/view/tokens/image";
import { domains } from "./load";

const guide = readFileSync(new URL("../../WALKTHROUGH.md", import.meta.url), "utf8");
const flat = guide.replace(/\s*\n>?\s*/g, " "); // line wrapping and quote marks removed
const byId = Object.fromEntries(domains.map((d) => [d.id, d])) as Record<DomainId, Domain>;

const count = (f: (d: Domain) => number) => Object.fromEntries(domains.map((d) => [d.id, f(d)])) as Record<DomainId, number>;
const bounds: Bounds = {
  examples: count((d) => d.examples.length),
  tokens: count((d) => d.n),
  aims: Object.fromEntries(domains.map((d) => [d.id, d.examples.map((ex) => ex.others.map((o) => o.target))])) as Bounds["aims"],
};

/** Examples and tokens are numbered from 1, as in the guide. */
const ex = (id: DomainId, e: number) => byId[id].examples[e - 1];
const context = (id: DomainId, e: number, mode: Mode) => targetContext(byId[id], mode, ex(id, e));
const says = (id: DomainId, e: number, mode: Mode) => byId[id].classes[context(id, e, mode).pred];
const truth = (id: DomainId, e: number) => byId[id].classes[ex(id, e).label];
const pct = (x: number) => Math.round(100 * x);
const act2 = (id: DomainId, e: number, brk: Break | null = null, drag: { key: number; value: number } | null = null) => {
  const x = ex(id, e);
  const p = pipeline(byId[id].params.attention, x.X, x.target, brk, drag);
  return { ...p, says: byId[id].classes[argmax(p.probs)] };
};

describe("WALKTHROUGH.md", () => {
  it("links to states that exist", () => {
    const links = [...guide.matchAll(/dkirkby\.github\.io\/attention\/(#[\w/]+)/g)].map((m) => m[1]);
    expect(links.length).toBeGreaterThan(15);
    // a hash that names an example or token the snapshot lacks does not round-trip,
    // and "alone", Act 1's default, is left out of the address
    for (const link of links) expect(formatHash(parseHash(link, bounds)), link).toBe(link);
  });

  it("uses no TeX spacing that GitHub mangles", () => {
    // GitHub's Markdown drops the backslash of \, \! \; and \: before the math is typeset
    expect(guide.match(/\\[,!;:]/g)).toBeNull();
  });

  it("describes audio example 1", () => {
    const e = ex("audio", 1);
    expect([e.target + 1, e.evidence.map((j) => j + 1)]).toEqual([12, [2]]);
    expect(e.token_kind![1]).toBe("clarinet C4");
    expect(e.token_kind![11]).toBe("echo of C4");
    // the other echo, after the same delay, and three notes too late to echo
    expect([e.token_kind![0], e.token_kind![10]]).toEqual(["flute A#4", "echo of A#4"]);
    expect(e.token_kind!.filter((k) => k.includes("echo"))).toHaveLength(2);
    expect(e.token_kind!.slice(6).filter((k) => k !== "silence" && !k.includes("echo"))).toHaveLength(3);
    const notes = (name: string) => e.token_kind!.filter((k) => k.startsWith(name)).length;
    expect([notes("brass"), notes("clarinet")]).toEqual([3, 1]);
    expect(says("audio", 1, "alone")).not.toBe("clarinet");
    expect(says("audio", 1, "uniform")).toBe("brass");
    expect(says("audio", 1, "local")).not.toBe("clarinet");
    const reach = context("audio", 1, "local").alpha.flatMap((a, j) => (a > 0 ? [j + 1] : []));
    expect(reach).toEqual([10, 11, 12, 13, 14]);
    const a = context("audio", 1, "attention").alpha;
    expect(says("audio", 1, "attention")).toBe("clarinet");
    expect(pct(a[1])).toBe(44);
    expect(pct(evidenceWeight(a, e) / (1 - a[11]))).toBe(83);
  });

  it("describes the other target of audio example 1", () => {
    const asked = currentExample(byId.audio, { example: 0, aim: 10 });
    expect(ex("audio", 1).others.map((o) => o.target)).toEqual([10]);
    expect([asked.evidence, byId.audio.classes[asked.label]]).toEqual([[0], "flute"]);
    const c = targetContext(byId.audio, "attention", asked);
    expect(byId.audio.classes[c.pred]).toBe("flute");
    expect(topTokens(c.alpha, 2).sort((a, b) => a - b)).toEqual([0, 10]);
  });

  it("describes the text examples", () => {
    const words = (e: number) => ex("text", e).tokens;
    const target = (e: number) => [ex("text", e).target + 1, words(e)[ex("text", e).target], truth("text", e)];
    const cues = (e: number) => ex("text", e).evidence.map((j) => words(e)[j]);
    const top = (e: number, k: number) => topTokens(context("text", e, "attention").alpha, k).map((j) => words(e)[j]);

    expect(flat).toContain(words(2).join(" "));
    expect([target(2), cues(2), ex("text", 2).evidence[0] + 1]).toEqual([[12, "bar", "sport"], ["gymnast"], 2]);
    expect([says("text", 2, "uniform"), says("text", 2, "local")]).toEqual(["nature", "nature"]);
    expect(pct(context("text", 2, "attention").alpha[1])).toBe(96);

    // the same sentence, another target: the button's, and example 4's own
    expect(ex("text", 2).others.map((o) => o.target + 1)).toEqual([9]);
    expect(words(4)).toEqual(words(2));
    expect(target(4)).toEqual([9, "ring", "money"]);
    expect(top(4, 2)).toEqual(["diamond", "jeweler"]);
    for (const j of topTokens(context("text", 4, "attention").alpha, 2)) {
      expect(Math.abs(context("text", 4, "attention").alpha[j] - 0.5)).toBeLessThan(0.05);
    }

    // the same word, another sentence; its cue is a neighbour and the window still errs
    expect(target(3).slice(1)).toEqual(["bar", "nature"]);
    expect(ex("text", 3).X[ex("text", 3).target]).toEqual(ex("text", 2).X[ex("text", 2).target]);
    expect(top(3, 3)).toEqual(["lagoon", "sand", "tide"]);
    expect(words(3).indexOf("sand")).toBe(ex("text", 3).target - 1);
    expect(says("text", 3, "local")).not.toBe("nature");

    for (const e of [5, 6]) {
      expect(words(e).join(" ")).toMatch(/and then there was a small pitch$/);
      expect(ex("text", e).evidence).toEqual([1]); // "only the second word says which kind"
    }
    expect(truth("text", 5)).not.toBe(truth("text", 6));

    // 1 to 7 were written, 8 is a random one, chosen as a miss
    expect(byId.text.examples.map((x) => x.payload!.written)).toEqual([...Array(7).fill(true), false]);
    for (let e = 1; e <= 7; e++) expect(says("text", e, "attention"), `e${e}`).toBe(truth("text", e));
    expect(cues(8)).toEqual(["champion"]);
    expect(ex("text", 8).evidence).toEqual([11]);
    expect(pct(context("text", 8, "attention").alpha[11])).toBe(3);
    expect(says("text", 8, "attention")).toBe(truth("text", 8));
    const rates = byId.text.stage0.evidence.map(pct);
    expect([Math.min(...rates), Math.max(...rates)]).toEqual([91, 94]);
  });

  it("describes image examples 4 and 7", () => {
    const e4 = ex("image", 4);
    expect([e4.target + 1, e4.evidence.map((j) => j + 1)]).toEqual([8, [5]]);
    expect(says("image", 4, "local")).not.toBe(truth("image", 4));
    for (const mode of ["alone", "uniform"] as const) {
      expect(says("image", 4, mode)).toBe(truth("image", 4));
      expect(Math.max(...context("image", 4, mode).probs)).toBeLessThan(0.6);
    }
    expect(says("image", 4, "attention")).toBe(truth("image", 4));
    const acc = byId.image.test_acc;
    expect(Math.round(acc.attention - acc.uniform)).toBe(20);

    const e7 = ex("image", 7);
    const a = context("image", 7, "attention").alpha;
    expect(e7.evidence).toHaveLength(2);
    expect(evidenceWeight(a, e7) / (1 - a[e7.target])).toBeGreaterThan(0.95);
    expect([says("image", 7, "attention"), truth("image", 7)]).toEqual(["galaxy", "star"]);
  });

  it("says what perfect seeing shows", () => {
    expect(flat).toContain(TRUTH_LABEL);
    // the share of a patch's light in its four brightest pixels: high for a point
    const point = (e: number, j: number) => {
      const { sharp, patch } = ex("image", e).payload as unknown as ImageExtras;
      const [r, c] = [Math.floor(j / 4) * patch, (j % 4) * patch];
      const px = sharp.slice(r, r + patch).flatMap((row) => row.slice(c, c + patch)).sort((a, b) => b - a);
      return px.slice(0, 4).reduce((a, b) => a + b, 0) / px.reduce((a, b) => a + b, 0);
    };
    expect(point(4, 4)).toBeGreaterThan(0.85); // patch 5, the star
    expect(point(4, 7)).toBeLessThan(0.7); // patch 8, "a little wider"
    expect(point(7, ex("image", 7).target)).toBeGreaterThan(0.85); // "really is a point"
    for (const e of byId.image.examples) {
      const o = objects(byId.image, e);
      expect(o[e.target]).toBe(byId.image.classes[e.label]);
      for (const j of e.evidence) expect(o[j]).toBe("star");
      expect(truthNote(byId.image, e)).toContain(`The target is a ${byId.image.classes[e.label]}:`);
    }
  });

  it("quotes Act 2's weights, drags and stress test", () => {
    const base = act2("text", 2);
    expect(argmax(base.scores)).toBe(1); // gymnast has the top score of all the keys
    expect(pct(base.weights[1])).toBe(96);
    expect(pct(act2("text", 2, "no_scale").weights[1])).toBe(99);
    // the slider runs past the lowest and highest score by at least 3
    const [lo, hi] = [Math.min(...base.logits) - 3, Math.max(...base.logits) + 3];
    expect(act2("text", 2, null, { key: 1, value: lo }).says).not.toBe("sport");
    expect(ex("text", 2).tokens[7]).toBe("diamond");
    expect(act2("text", 2, null, { key: 7, value: hi }).says).toBe("money");

    const scaled = DK_STOPS.map((dk) => stressSummary(dk, true).medianMaxWeight);
    expect(Math.min(...scaled).toFixed(2)).toBe("0.24");
    expect(Math.max(...scaled).toFixed(2)).toBe("0.27");
    const off = stressSummary(512, false);
    expect(off.medianMaxWeight).toBeGreaterThan(0.99);
    expect(off.meanEntropyBits).toBeLessThan(0.2);
  });

  it("says what breaking the math does to audio example 1", () => {
    expect(act2("audio", 1).says).toBe("clarinet");
    expect(act2("audio", 1, "no_softmax").says).toBe("flute");
    expect(Math.min(...act2("audio", 1, "no_softmax").weights)).toBeLessThan(0);
    expect(act2("audio", 1, "no_scale").says).toBe("clarinet");
    expect(act2("audio", 1, "k_for_v").says).toBe("organ");
  });

  it("quotes Act 3's losses and predictions", () => {
    const D = byId.audio;
    const e = ex("audio", 4);
    expect(truth("audio", 4)).toBe("flute");
    const now = (w: Weights) => pipeline(params(D, w), e.X, e.target, null, null);
    const pred = (w: Weights) => D.classes[argmax(now(w).probs)];
    expect([D.n * D.n, 3 * D.d * D.d_k, 3 * byId.text.d * byId.text.d_k, D.step.t.length]).toEqual([256, 48, 96, 256]);

    let w = scaleMatrix(pretrained(D), "W_Q", 0);
    for (const a of now(w).weights) expect(a).toBeCloseTo(1 / 16, 12);
    expect(pred(w)).toBe("brass");
    const losses = [loss(D, w)];
    for (let i = 0; i < 2; i++) {
      w = takeStep(D, w, 0.1).next;
      if (i === 0) expect(pred(w)).toBe("flute");
      losses.push(loss(D, w));
    }
    expect(losses.map((x) => x.toFixed(1))).toEqual(["5.1", "0.2", "0.1"]);
    expect(Math.max(...now(scaleMatrix(pretrained(D), "W_Q", 2)).weights)).toBeGreaterThan(Math.max(...now(pretrained(D)).weights));

    expect(flat).toContain(`Load random (seed ${D.random.seed})`);
    expect(loss(D, random(D)).toFixed(1)).toBe("7.3");
    const run = (lr: number, n: number) => {
      const out: number[] = [];
      for (let i = 0, r = random(D); i < n; i++) {
        const s = takeStep(D, r, lr);
        r = s.next;
        out.push(s.after - s.before);
      }
      return out;
    };
    expect(run(0.03, 6).every((d) => d < 0)).toBe(true); // falls slowly
    const fast = run(0.3, 6); // falls for a few steps, then climbs
    expect(fast.slice(0, 3).every((d) => d < 0)).toBe(true);
    expect(fast.slice(3).some((d) => d > 0)).toBe(true);
  });

  it("names controls the page has", () => {
    const source = ["stream", "act1", "act2", "act3"].map((f) => readFileSync(new URL(`../src/view/${f}.ts`, import.meta.url), "utf8")).join("\n");
    for (const label of [
      "▶ Play clip", "▶ Play selected frame", "Uniform average", "Local window", "Attention", "Remove the softmax", "Remove ÷√dₖ",
      "Use K in place of V", "Divide the scores by √dₖ", "×0", "×2", "Restore", "Load pre-trained", "Load random (seed ", "Step", "Next example →",
      "Shuffle tokens", "Reset", "Make this the target",
    ]) {
      expect(flat, `the guide names ${label}`).toContain(label);
      expect(source, `the page has ${label}`).toContain(label);
    }
  });
});
