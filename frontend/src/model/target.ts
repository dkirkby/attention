// Which token of an example is being classified. Each example comes with its own
// target; some hold other tokens the generator would also have allowed, whose class
// is known (Example.others). Choosing one gives the same example with another
// question: the same X, another target, answer and evidence.

import type { Domain, Example, Target } from "./types";

/** Every token of this example that can be the target, in order. */
export function possibleTargets(ex: Example): Target[] {
  return [{ target: ex.target, label: ex.label, evidence: ex.evidence }, ...ex.others].sort((a, b) => a.target - b.target);
}

/** The example on screen, asked about its chosen target (`aim`; null: its own). */
export function currentExample(dom: Domain, st: { example: number; aim: number | null }): Example {
  const ex = dom.examples[st.example];
  const chosen = st.aim === null ? undefined : ex.others.find((o) => o.target === st.aim);
  return chosen ? { ...ex, ...chosen } : ex;
}
