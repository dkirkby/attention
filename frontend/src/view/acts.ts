// The three Acts' frames: each Act's heading and panel layout, with the shared
// token stream mounted in its first panel. A panel with a stage number is still
// a placeholder; the others are filled by their Act's view (PLAN.md §5.2–5.4).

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
    panels: [{ title: "The token stream" }, { title: "Context simulator" }, { title: "Prediction" }],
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

/** Builds the frames; returns each Act's panel bodies, in FRAMES order. */
export function mountActs(shell: Shell, stream: Stream, store: Store): Record<Act, HTMLElement[]> {
  const slots = {} as Record<Act, HTMLElement>;
  const bodies = {} as Record<Act, HTMLElement[]>;
  for (const a of ACTS) {
    const f = FRAMES[a];
    const panels = f.panels.map((p, i) => {
      const body = h("div", { class: "panel-body" });
      if (i === 0) slots[a] = body;
      else if (p.stage) body.append(h("p", { class: "placeholder" }, `Built in Stage ${p.stage}.`));
      return h("article", { class: `panel${i === 0 ? " panel-stream" : ""}` }, h("h2", {}, p.title), body);
    });
    bodies[a] = panels.map((el) => el.querySelector(".panel-body") as HTMLElement);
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
  return bodies;
}
