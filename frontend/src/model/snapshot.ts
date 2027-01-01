// Loading and validating the snapshot. validateDomain is DOM-free so the tests
// use the same checks the app does. Every fetch goes through BASE_URL: the site
// lives under /attention/, so a leading-slash path would 404 in production.

import type { Domain, Manifest } from "./types";

export const SCHEMA_VERSION = 1;

function shape(x: unknown): number[] {
  const s: number[] = [];
  let cur: unknown = x;
  while (Array.isArray(cur)) {
    s.push(cur.length);
    cur = cur[0];
  }
  return s;
}

function expectShape(errors: string[], what: string, x: unknown, want: number[]): void {
  const got = shape(x);
  if (got.length !== want.length || got.some((v, i) => v !== want[i])) {
    errors.push(`${what}: shape [${got}] , expected [${want}]`);
  }
}

/** Every structural promise the views rely on; returns the failures. */
export function validateDomain(dom: Domain): string[] {
  const e: string[] = [];
  if (dom.schema_version !== SCHEMA_VERSION) e.push(`schema_version ${dom.schema_version}`);
  const { d, d_k, d_v, n } = dom;
  const nClasses = dom.classes.length;
  if (dom.shape.reduce((a, b) => a * b, 1) !== n) e.push("shape does not multiply to n");
  for (const mode of ["alone", "uniform", "local", "attention"] as const) {
    const p = dom.params[mode];
    expectShape(e, `${mode}.W_V`, p.W_V, [d, d_v]);
    const hidden = p.readout.b1.length;
    expectShape(e, `${mode}.W1`, p.readout.W1, [d + d_v, hidden]);
    expectShape(e, `${mode}.W2`, p.readout.W2, [hidden, nClasses]);
    expectShape(e, `${mode}.b2`, p.readout.b2, [nClasses]);
  }
  expectShape(e, "attention.W_Q", dom.params.attention.W_Q, [d, d_k]);
  expectShape(e, "attention.W_K", dom.params.attention.W_K, [d, d_k]);
  expectShape(e, "random.W_Q", dom.random.W_Q, [d, d_k]);
  expectShape(e, "random.W_K", dom.random.W_K, [d, d_k]);
  expectShape(e, "random.W_V", dom.random.W_V, [d, d_v]);
  expectShape(e, "local.neighbours", dom.local.neighbours, [n, dom.local.neighbours[0]?.length ?? 0]);
  if (dom.params.local.offset_logits?.length !== dom.local.neighbours[0]?.length) e.push("local offsets mismatch");
  for (const ex of dom.examples) {
    expectShape(e, `${ex.id}.X`, ex.X, [n, d]);
    if (ex.tokens.length !== n) e.push(`${ex.id}: ${ex.tokens.length} tokens`);
    if (!(ex.target >= 0 && ex.target < n)) e.push(`${ex.id}: target ${ex.target}`);
    if (!(ex.label >= 0 && ex.label < nClasses)) e.push(`${ex.id}: label ${ex.label}`);
    if (!Array.isArray(ex.others)) e.push(`${ex.id}: no list of other targets`);
  }
  const B = dom.step.X.length;
  expectShape(e, "step.X", dom.step.X, [B, n, d]);
  if (dom.step.t.length !== B || dom.step.y.length !== B) e.push("step batch lengths differ");
  if (dom.step.lr.length !== 3) e.push("expected three learning-rate stops");
  return e;
}

export function dataUrl(path: string): string {
  return `${import.meta.env.BASE_URL}data/${path}`;
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(dataUrl(path));
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

export async function loadSnapshot(): Promise<{ manifest: Manifest; domains: Domain[] }> {
  const manifest = await getJson<Manifest>("manifest.json");
  const domains = await Promise.all(manifest.domains.map((id) => getJson<Domain>(`${id}.json`)));
  for (const dom of domains) {
    const errors = validateDomain(dom);
    if (errors.length) throw new Error(`${dom.id}.json is invalid: ${errors.join("; ")}`);
  }
  return { manifest, domains };
}
