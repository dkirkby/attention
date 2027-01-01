// Act 1 — the problem attention solves (PLAN.md §5.2).
//
// The context simulator: four ways for the target to gather context, each with
// its own trained readout, as radio cards that show that mode's prediction for
// this example and its held-out test accuracy. The chosen mode's weights onto
// the target are drawn as arcs over the token stream and listed, with the
// class probabilities, in the prediction panel. Every number is computed from
// the snapshot here (model/context.ts) or read from it (test accuracies, the
// findability rates); none is written into this file.

import { evidenceWeight, targetContext, topTokens } from "../model/context";
import { currentExample } from "../model/target";
import { MODES, type Domain, type Mode } from "../model/types";
import type { State, Store } from "../state";
import { h } from "./dom";
import type { Stream } from "./stream";
import { tokenDesc, tokenNoun, tokenNouns } from "./tokens/names";

const MODE_NAMES: Record<Mode, string> = {
  alone: "Alone",
  uniform: "Uniform average",
  local: "Local window",
  attention: "Attention",
};

const TAKEAWAY: Record<Mode, string> = {
  alone: "Alone, the target cannot decide: whatever settles its class is somewhere else in the sequence.",
  uniform: "An average lets context in, but the token that decides is diluted by every token that does not.",
  local: "A fixed window reads only the neighbours, and the token that decides is usually farther away.",
  attention: "Attention weighs every token by how well it matches the target, so the token that decides gets the weight wherever it is.",
};

/** What settles the target's class, in each domain: facts about the generator. */
const WHERE: Record<Domain["id"], string> = {
  audio: "The echo keeps its note's pitch but loses its timbre. The note that made it is earlier in the clip.",
  image: "A faint compact source: star or small galaxy? Only the seeing, measured on a bright star elsewhere in the field, can tell.",
  text: "Each ambiguous word has four senses. Cue words elsewhere in the sentence, sometimes just one, say which is meant.",
};

function howText(dom: Domain, mode: Mode): string {
  const r = dom.local.radius;
  switch (mode) {
    case "alone":
      return "Only the target's own features.";
    case "uniform":
      return `Every ${tokenNoun(dom)} weighted the same, 1/${dom.n}.`;
    case "local":
      return dom.layout === "grid"
        ? `A learned weighting of the ${(2 * r + 1) ** 2} patches around the target.`
        : `A learned weighting of the ${2 * r + 1} ${tokenNouns(dom)} around the target (±${r}).`;
    case "attention":
      return "Weights computed from the tokens themselves: softmax(q·k / √dₖ).";
  }
}

function pct(x: number): string {
  const p = 100 * x;
  return p > 0 && p < 0.5 ? "<1%" : `${p.toFixed(0)}%`;
}

function bar(frac: number, cls: string): HTMLElement {
  return h("span", { class: `hbar ${cls}`, "aria-hidden": "true" }, h("span", { style: `width:${(100 * Math.min(1, frac)).toFixed(1)}%` }));
}

export function mountAct1(sim: HTMLElement, out: HTMLElement, store: Store, domains: Map<string, Domain>, stream: Stream): void {
  const dom = (st: State) => domains.get(st.domain)!;
  const example = (st: State) => currentExample(dom(st), st);

  // ---- the context simulator ------------------------------------------------
  const where = h("p", { class: "where" });
  const cards = MODES.map((mode) => {
    const input = h("input", { type: "radio", name: "act1-mode", value: mode });
    input.addEventListener("change", () => store.set({ mode }));
    const acc = h("span", { class: "mode-acc" });
    const meter = h("span", { class: "meter", "aria-hidden": "true" }, h("span", { class: "meter-fill" }), h("span", { class: "meter-chance" }));
    const how = h("p", { class: "mode-how" });
    const pred = h("p", { class: "mode-pred" });
    const card = h(
      "label",
      { class: "mode-card" },
      input,
      h("span", { class: "mode-body" }, h("span", { class: "mode-head" }, h("span", { class: "mode-name" }, MODE_NAMES[mode]), acc), meter, how, pred),
    );
    return { mode, card, input, acc, meter, how, pred };
  });
  sim.append(where, h("div", { class: "mode-cards", role: "radiogroup", "aria-label": "How the target gathers context" }, ...cards.map((c) => c.card)));

  // ---- the prediction panel ---------------------------------------------------
  const weightsHead = h("h3", {});
  const weights = h("div", { class: "weights" });
  const evidence = h("p", { class: "evidence" });
  const probs = h("div", { class: "probs" });
  const takeaway = h("p", { class: "takeaway" });
  const rate = h("p", { class: "rate" });
  out.append(weightsHead, weights, evidence, h("h3", {}, "Class probabilities"), probs, takeaway, rate);

  const render = () => {
    const st = store.get();
    const d = dom(st);
    const ex = example(st);
    where.textContent = WHERE[d.id];

    for (const c of cards) {
      const ctx = targetContext(d, c.mode, ex);
      const acc = d.test_acc[c.mode];
      c.input.checked = c.mode === st.mode;
      c.card.classList.toggle("is-chosen", c.mode === st.mode);
      c.acc.textContent = `test ${acc.toFixed(1)}%`;
      c.acc.title = `Accuracy of this mode's trained readout on held-out test examples; chance is ${d.chance.toFixed(0)}%.`;
      (c.meter.firstChild as HTMLElement).style.width = `${acc}%`;
      (c.meter.lastChild as HTMLElement).style.left = `${d.chance}%`;
      c.how.textContent = howText(d, c.mode);
      const right = ctx.pred === ex.label;
      c.pred.replaceChildren(
        "→ ",
        h("b", {}, d.classes[ctx.pred]),
        ` ${pct(ctx.probs[ctx.pred])} `,
        h("span", { class: `verdict ${right ? "is-right" : "is-wrong"}` }, right ? "✓ right" : `✗ wrong (it is ${d.classes[ex.label]})`),
      );
    }

    const ctx = targetContext(d, st.mode, ex);
    weightsHead.textContent = `${MODE_NAMES[st.mode]}: weights onto the target`;
    const top = topTokens(ctx.alpha, 5).filter((j) => ctx.alpha[j] >= 0.005);
    const shown = top.reduce((s, j) => s + ctx.alpha[j], 0);
    weights.replaceChildren(
      ...top.map((j) =>
        h(
          "div",
          { class: `wrow${ex.evidence.includes(j) ? " is-evidence" : ""}${j === ex.target ? " is-self" : ""}` },
          (() => {
            const name = j === ex.target ? `${tokenDesc(d, ex, j)}, itself` : tokenDesc(d, ex, j);
            return h("span", { class: "wlabel", title: name }, name);
          })(),
          bar(ctx.alpha[j], "hbar-alpha"),
          h("span", { class: "wval" }, pct(ctx.alpha[j])),
        ),
      ),
      ...(ctx.alpha.length - top.length > 0 && 1 - shown >= 0.005
        ? [h("p", { class: "wrest" }, `${ctx.alpha.length - top.length} others: ${pct(1 - shown)} together`)]
        : []),
    );

    const ev = evidenceWeight(ctx.alpha, ex);
    const self = ctx.alpha[ex.target];
    const names = ex.evidence.map((j) => tokenDesc(d, ex, j)).join(" and ");
    const share = self < 1 - 1e-9 ? ev / (1 - self) : 0;
    // The rate below allows misses; when this example is one, say so rather than leave
    // the arcs to contradict the takeaway.
    const miss = st.mode === "attention" && share <= 0.5;
    // the other honest case: attention found the deciding tokens and the readout still erred
    const foundButWrong = st.mode === "attention" && !miss && ctx.pred !== ex.label;
    evidence.replaceChildren(
      h("span", { class: "tag tag-evidence" }, "decides"),
      ` ${names}: ${pct(ev)} of the weight`,
      self < 1 - 1e-9 ? `, ${pct(share)} of the weight off the target.` : ".",
      ...(miss ? [h("span", { class: "miss" }, " Here attention mostly misses it: this example is one of the exceptions counted below.")] : []),
      ...(foundButWrong
        ? [h("span", { class: "miss" }, ` Attention found the deciding ${ex.evidence.length > 1 ? tokenNouns(d) : tokenNoun(d)} here, but the readout still got the class wrong: finding the right tokens is necessary, not sufficient.`)]
        : []),
    );

    probs.replaceChildren(
      ...d.classes.map((name, c) =>
        h(
          "div",
          { class: `prow${c === ctx.pred ? " is-pred" : ""}` },
          h("span", { class: "plabel" }, name, c === ex.label ? h("span", { class: "truth" }, " (true)") : null),
          bar(ctx.probs[c], "hbar-prob"),
          h("span", { class: "wval" }, pct(ctx.probs[c])),
        ),
      ),
    );

    takeaway.textContent = TAKEAWAY[st.mode];
    if (st.mode === "attention") {
      const lo = Math.min(...d.stage0.evidence);
      const hi = Math.max(...d.stage0.evidence);
      const range = lo.toFixed(2) === hi.toFixed(2) ? pct(lo) : `${pct(lo)}–${pct(hi)}`;
      rate.textContent = `Across held-out test examples, the deciding ${tokenNouns(d)} get most of the weight off the target in ${range} of them, depending on the class (Stage 0, 3 seeds).`;
      rate.hidden = false;
    } else rate.hidden = true;
  };

  stream.setArcSource(1, (st) => targetContext(dom(st), st.mode, example(st)).alpha);
  store.subscribe(render);
  render();
}

