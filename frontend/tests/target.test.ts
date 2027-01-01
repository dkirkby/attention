// Choosing another target asks a new question of the same example.
import { describe, expect, it } from "vitest";
import { targetContext } from "../src/model/context";
import { currentExample, possibleTargets } from "../src/model/target";
import { targetNote } from "../src/view/stream";
import { domains } from "./load";

const byId = Object.fromEntries(domains.map((d) => [d.id, d]));

describe("the chosen target", () => {
  it("is the example's own unless another is chosen", () => {
    for (const d of domains) d.examples.forEach((ex, example) => expect(currentExample(d, { example, aim: null })).toBe(ex));
  });

  it("changes the question and nothing else", () => {
    for (const d of domains) {
      d.examples.forEach((ex, example) => {
        for (const o of ex.others) {
          const now = currentExample(d, { example, aim: o.target });
          expect(now).toEqual({ ...ex, target: o.target, label: o.label, evidence: o.evidence });
          expect(now.X).toBe(ex.X);
          expect(possibleTargets(ex).map((t) => t.target)).toContain(ex.target);
        }
      });
    }
  });

  it("text examples 2 and 4, one sentence, meet in the middle", () => {
    const [two, four] = [byId.text.examples[1], byId.text.examples[3]];
    const asked = currentExample(byId.text, { example: 1, aim: four.target });
    expect([asked.target, asked.label, asked.evidence]).toEqual([four.target, four.label, four.evidence]);
    expect(targetContext(byId.text, "attention", asked)).toEqual(targetContext(byId.text, "attention", four));
    expect(four.others.map((o) => o.target)).toEqual([two.target]);
  });

  it("says what else can be the target, or why nothing can", () => {
    const note = (id: string, e: number) => targetNote(byId[id], byId[id].examples[e - 1], byId[id].examples[e - 1].target);
    expect(note("audio", 1)).toBe("The target can also be frame 11 (echo of A#4). Select it to switch.");
    expect(note("text", 8)).toMatch(/ or word 8 \(scale\)\. Select one to switch\.$/);
    for (let e = 1; e <= 8; e++) expect(note("image", e)).toMatch(/^No other patch/);
    const text2 = byId.text.examples[1];
    expect(targetNote(byId.text, text2, 8)).toContain("word 12 (bar)"); // the way back
  });
});
