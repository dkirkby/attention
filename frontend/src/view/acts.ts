// The three Acts' frames. Stage 2 gives each its heading and panel layout, with
// the shared token stream mounted in its first panel; Stages 3–5 fill in the
// rest (PLAN.md §5.2–5.4).

import { ACTS, type Act, type Store } from "../state";
import { h } from "./dom";
import type { Shell } from "./shell";
import type { Stream } from "./stream";

interface Frame {
  title: string;
  question: string;
  panels: { title: string; stage?: number }[];
}

const FRAMES: Record<Act, Frame> = {
  1: {
    title: "Act 1 · The problem attention solves",
    question: "One token alone is ambiguous. Which other tokens should it read, and how much of each?",
    panels: [{ title: "The token stream" }, { title: "Context simulator", stage: 3 }, { title: "Prediction", stage: 3 }],
  },
  2: {
    title: "Act 2 · The formula",
    question: "How does the target decide which tokens matter? Follow one query through the equation.",
    panels: [
      { title: "The token stream" },
      { title: "1. Match", stage: 4 },
      { title: "2. Scale", stage: 4 },
      { title: "3. Normalize", stage: 4 },
      { title: "4. Mix", stage: 4 },
    ],
  },
  3: {
    title: "Act 3 · What is learned",
    question: "Only three small matrices are stored. Everything else is computed fresh for each input.",
    panels: [{ title: "The token stream" }, { title: "Parameters", stage: 5 }, { title: "Transformation", stage: 5 }, { title: "Proof", stage: 5 }],
  },
};

export function mountActs(shell: Shell, stream: Stream, store: Store): void {
  const slots = {} as Record<Act, HTMLElement>;
  for (const a of ACTS) {
    const f = FRAMES[a];
    const panels = f.panels.map((p, i) => {
      const body = h("div", { class: "panel-body" });
      if (i === 0) slots[a] = body;
      else body.append(h("p", { class: "placeholder" }, `Built in Stage ${p.stage}.`));
      return h("article", { class: `panel${i === 0 ? " panel-stream" : ""}` }, h("h2", {}, p.title), body);
    });
    shell.panels[a].append(
      h("header", { class: "act-head" }, h("h2", {}, f.title), h("p", { class: "question" }, f.question)),
      h("div", { class: `panels panels-act${a}` }, ...panels),
    );
  }
  const place = () => {
    const slot = slots[store.get().act];
    if (stream.el.parentElement !== slot) slot.append(stream.el);
  };
  store.subscribe(place);
  place();
}
