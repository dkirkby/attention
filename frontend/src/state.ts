// The one session state, and its URL hash.
//
// Views render the state and own no math; they never talk to each other, only
// to this store. The domain, example and selected token are shared across the
// three Acts, so switching tab never loses what the class is looking at.
//
// The hash carries act, domain, example, a chosen target, token and Act 1's context
// mode, e.g. `#act1/audio/e4/target9/t7/attention`. After the domain each part is read by its
// form, so any of them may be left out: no target means the example's own, no token
// means the target, no mode
// means "alone", where Act 1's story starts.
//
// so a lecture slide can link straight to a state. The hash uses the numbers
// shown on screen: examples and tokens count from 1 there ("Example 4 of 8",
// patches "#1".."#16"), from 0 in code and in the snapshot's ids (e0..e7).
// Anything unreadable falls back to the default for that part alone, so a
// hand-edited link still opens.

import { MODES, type Mode } from "./model/types";

export const ACTS = [1, 2, 3] as const;
export type Act = (typeof ACTS)[number];

export const DOMAIN_IDS = ["audio", "image", "text"] as const;
export type DomainId = (typeof DOMAIN_IDS)[number];

export interface State {
  act: Act;
  domain: DomainId;
  example: number; // index into the domain's examples
  aim: number | null; // the token chosen as the target; null: the example's own
  token: number | null; // the selected token; null: the target
  mode: Mode; // Act 1's context simulator
}

// Audio first: in its example 1 only attention is right (the echo's source is far
// outside the local window), so the opening screen shows the problem.
export const DEFAULT_STATE: State = { act: 1, domain: "audio", example: 0, aim: null, token: null, mode: "alone" };

/** What the hash may name: how many examples and tokens each domain has, and which
 *  tokens of each example can be chosen as its target. */
export interface Bounds {
  examples: Record<DomainId, number>;
  tokens: Record<DomainId, number>;
  aims: Record<DomainId, number[][]>;
}

export function parseHash(hash: string, bounds: Bounds): State {
  const parts = hash.replace(/^#/, "").split("/");
  const s: State = { ...DEFAULT_STATE };
  const act = /^act([123])$/.exec(parts[0] ?? "");
  if (act) s.act = Number(act[1]) as Act;
  if ((DOMAIN_IDS as readonly string[]).includes(parts[1] ?? "")) s.domain = parts[1] as DomainId;
  else return s; // without a domain, an example or token number means nothing
  let aim: number | null = null;
  for (const part of parts.slice(2)) {
    const ex = /^e(\d+)$/.exec(part);
    const tok = /^t(\d+)$/.exec(part);
    const tgt = /^target(\d+)$/.exec(part);
    if (ex && Number(ex[1]) >= 1 && Number(ex[1]) <= bounds.examples[s.domain]) s.example = Number(ex[1]) - 1;
    else if (tok && Number(tok[1]) >= 1 && Number(tok[1]) <= bounds.tokens[s.domain]) s.token = Number(tok[1]) - 1;
    else if (tgt) aim = Number(tgt[1]) - 1;
    else if ((MODES as readonly string[]).includes(part)) s.mode = part as Mode;
  }
  // checked last: which targets there are depends on the example
  if (aim !== null && bounds.aims[s.domain][s.example].includes(aim)) s.aim = aim;
  return s;
}

export function formatHash(s: State): string {
  const aim = s.aim === null ? "" : `/target${s.aim + 1}`;
  const tok = s.token === null ? "" : `/t${s.token + 1}`;
  const mode = s.mode === DEFAULT_STATE.mode ? "" : `/${s.mode}`;
  return `#act${s.act}/${s.domain}/e${s.example + 1}${aim}${tok}${mode}`;
}

/**
 * Keeps a patch consistent: a new domain starts at its first example, and a new
 * example (or domain) starts on its own target, because a token index means a
 * different token, or none, in another example. A newly chosen target is selected.
 */
export function reduce(s: State, patch: Partial<State>): State {
  const next: State = { ...s, ...patch };
  if (patch.domain !== undefined && patch.domain !== s.domain) {
    if (patch.example === undefined) next.example = 0;
    if (patch.aim === undefined) next.aim = null;
    if (patch.token === undefined) next.token = null;
  } else if (patch.example !== undefined && patch.example !== s.example) {
    if (patch.aim === undefined) next.aim = null;
    if (patch.token === undefined) next.token = null;
  } else if (patch.aim !== undefined && patch.aim !== s.aim && patch.token === undefined) {
    next.token = null;
  }
  return next;
}

export function sameState(a: State, b: State): boolean {
  return a.act === b.act && a.domain === b.domain && a.example === b.example && a.aim === b.aim && a.token === b.token && a.mode === b.mode;
}

/** Why the state changed: views animate only on a deliberate click. */
export type Cause = "click" | "hash" | "init";

export type Listener = (s: State, prev: State, cause: Cause) => void;

export class Store {
  private s: State;
  private listeners: Listener[] = [];

  constructor(initial: State) {
    this.s = initial;
  }

  get(): State {
    return this.s;
  }

  set(patch: Partial<State>, cause: Cause = "click"): void {
    const prev = this.s;
    const next = reduce(prev, patch);
    if (sameState(prev, next)) return;
    this.s = next;
    for (const fn of this.listeners) fn(next, prev, cause);
  }

  subscribe(fn: Listener): () => void {
    this.listeners.push(fn);
    return () => {
      this.listeners = this.listeners.filter((f) => f !== fn);
    };
  }
}
