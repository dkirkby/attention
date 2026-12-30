// The three Acts' frames: each Act's heading and panel layout, with the shared
// token stream mounted in its first panel. A panel with a stage number is still
// a placeholder; the others are filled by their Act's view (PLAN.md §5.2–5.4).

import { ACTS, type Act, type Store } from "../state";
import { h } from "./dom";
import { ACT_TITLES, WALKTHROUGH_URL, type Shell } from "./shell";
import type { Stream } from "./stream";

interface Frame {
  title: string;
  question: string;
  panels: { title: string; stage?: number }[];
  /** The bridge to what comes next: a sentence, and the Act it leads to, if any. */
  next: { text: string; act?: Act };
}

const FRAMES: Record<Act, Frame> = {
  1: {
    title: "Act 1 · The problem attention solves",
    question: "One token alone is ambiguous. Which other tokens should it read, and how much of each?",
    panels: [{ title: "The token stream" }, { title: "Context simulator" }, { title: "Prediction" }],
    next: { text: "Attention's weights are not fixed in advance: they are computed from the tokens, for every input. How?", act: 2 },
  },
  2: {
    title: "Act 2 · The formula",
    question: "How does the target decide which tokens matter? Follow one query through the equation.",
    panels: [
      { title: "The token stream" },
      { title: "1. Match" },
      { title: "2. Scale" },
      { title: "3. Normalize" },
      { title: "4. Mix" },
    ],
    next: { text: "Every step of the formula is fixed arithmetic. The only things that can be learned are where q, k and v come from.", act: 3 },
  },
  3: {
    title: "Act 3 · What is learned",
    question: "Only three small matrices are stored. Everything else is computed fresh for each input.",
    panels: [{ title: "The token stream" }, { title: "Parameters" }, { title: "Transformation" }, { title: "Proof" }],
    next: { text: "Shuffle showed that attention alone ignores order. Position encodings, next in the course, add it." },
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
    const go = f.next.act;
    const nextBtn = go
      ? h("button", { type: "button", class: "next-act" }, `Next: ${ACT_TITLES[go]} →`)
      : h("a", { class: "next-act", href: WALKTHROUGH_URL, target: "_blank", rel: "noopener" }, "The guided walkthrough ↗");
    if (go)
      nextBtn.addEventListener("click", () => {
        store.set({ act: go });
        window.scrollTo(0, 0); // instant: nothing animates
        document.getElementById(`tab-act${go}`)?.focus({ preventScroll: true });
      });
    shell.panels[a].append(
      h("header", { class: "act-head" }, h("h2", {}, f.title), h("p", { class: "question" }, f.question)),
      h("div", { class: `panels panels-act${a}` }, ...panels),
      h("footer", { class: "act-next" }, h("p", {}, f.next.text), nextBtn),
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
