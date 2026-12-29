// Act 2 — the formula (PLAN.md §5.3).
//
// The target's query is followed through the equation in four cards: match
// (q·k in the plane, exact at d_k = 2, and the score matrix), scale (the
// trained model's √d_k, and a stress test on random vectors), normalize (the
// softmax, with one score that can be dragged) and mix (the value rows
// blended by the weights, and the readout's prediction). The selected token
// is the key being inspected: clicking a key anywhere selects it.
//
// The banner's terms and the cards light each other on hover or focus. One
// "break the math" toggle at a time recomputes every card and the prediction,
// and the banner strikes out the broken term. The dragged score and the
// toggles are view state, not in the URL; the drag resets when the domain,
// example or selected key changes. Every number is computed here or in
// model/; none is written into this file.

import katex from "katex";
import "katex/dist/katex.min.css";
import { pipeline, type PipelineTrace, type ScoreOverride } from "../model/act2";
import { argmax, topTokens } from "../model/context";
import { softmax } from "../model/linalg";
import { DK_STOPS, STRESS_TOKENS, STRESS_TRIALS, stressSummary, type StressSummary } from "../model/stress";
import type { Break, Domain, Example, Vector } from "../model/types";
import type { State, Store } from "../state";
import { fmt, h, s, sub } from "./dom";
import type { Stream } from "./stream";
import { tokenDesc, tokenNoun } from "./tokens/names";

type Term = "q" | "k" | "scale" | "softmax" | "v";

const CARD_TERMS: Term[][] = [["q", "k"], ["scale"], ["softmax"], ["v"]];

const CHIPS: { term: Term; tex: string; name: string; gloss: string }[] = [
  { term: "q", tex: "Q", name: "Query", gloss: "what the target looks for" },
  { term: "k", tex: "K", name: "Key", gloss: "what each token offers to be matched by" },
  { term: "scale", tex: "\\sqrt{d_k}", name: "Scale", gloss: "keeps the scores in range" },
  { term: "softmax", tex: "\\mathrm{softmax}", name: "Normalize", gloss: "weights that sum to 1" },
  { term: "v", tex: "V", name: "Value", gloss: "what each token passes on" },
];

const BREAK_LABEL: Record<Break, string> = {
  no_softmax: "Remove the softmax",
  no_scale: "Remove ÷√dₖ",
  k_for_v: "Use K in place of V",
};

const BREAK_WHAT: Record<Break, string> = {
  no_softmax: "Without the softmax, the scaled scores weight the values directly: they can be negative, and they need not sum to 1.",
  no_scale: "Without the scale, the softmax sees the raw scores, √dₖ times larger, so its weights are sharper.",
  k_for_v: "With K in place of V, the target blends what each token offers to be matched by, not what it carries.",
};

const T = (term: Term, body: string) => `\\htmlClass{term-${term}}{${body}}`;
const X = (body: string) => `\\htmlClass{is-broken}{\\cancel{${body}}}`;

function equationTex(brk: Break | null): string {
  const Q = T("q", "Q");
  const K = T("k", "K");
  const V = T("v", "V");
  const sm = T("softmax", brk === "no_softmax" ? X("\\mathrm{softmax}") : "\\mathrm{softmax}");
  const scale = T("scale", brk === "no_scale" ? X("\\sqrt{d_k}") : "\\sqrt{d_k}");
  const value = brk === "k_for_v" ? `${T("v", X("V"))}\\,${T("k", "K")}` : V;
  return `\\mathrm{Attention}(${Q}, ${K}, ${V}) = ${sm}\\!\\left(\\frac{${Q}\\,${T("k", "K^{\\top}")}}{${scale}}\\right)${value}`;
}

const KATEX_OPTS = {
  throwOnError: false,
  strict: "ignore" as const,
  trust: (ctx: { command: string }) => ctx.command === "\\htmlClass",
};

function pct(x: number): string {
  const p = 100 * x;
  return p > 0 && p < 0.5 ? "<1%" : `${p.toFixed(0)}%`;
}

function norm(v: Vector): number {
  return Math.hypot(...v);
}

/**
 * Places labels just beyond points, outward from a centre; when that spot is
 * taken (points close together or vectors pointing the same way), a label
 * steps sideways, then farther out.
 */
function labelPlacer(cx: number, cy: number): (x: number, y: number, gap?: number) => { x: number; y: number } {
  const placed: { x: number; y: number }[] = [];
  return (x, y, gap = 12) => {
    const dx = x - cx;
    const dy = y - cy;
    const r = Math.hypot(dx, dy);
    const [ux, uy] = r > 1e-6 ? [dx / r, dy / r] : [0.7071, -0.7071];
    const tries: [number, number][] = [[gap, 0], [gap, 16], [gap, -16], [gap + 14, 0], [gap + 14, 18], [gap + 14, -18], [gap + 28, 0]];
    let best = { x: x + ux * gap, y: y + uy * gap };
    for (const [a, b] of tries) {
      const c = { x: x + ux * a - uy * b, y: y + uy * a + ux * b };
      if (placed.every((p) => Math.hypot(p.x - c.x, p.y - c.y) > 17)) {
        best = c;
        break;
      }
    }
    placed.push(best);
    return { x: best.x, y: best.y + 4 };
  };
}

/** SVG text with a subscript: "k" and "12" → k₁₂. */
function svgSub(base: string, index: string | number, attrs: Record<string, string | number>): SVGTextElement {
  return s("text", attrs, base, s("tspan", { "baseline-shift": "sub", "font-size": "0.72em" }, String(index)));
}

export function mountAct2(bodies: HTMLElement[], store: Store, domains: Map<string, Domain>, stream: Stream): void {
  const dom = (st: State) => domains.get(st.domain)!;
  const example = (st: State) => dom(st).examples[st.example];
  const keyOf = (st: State) => st.token ?? example(st).target;

  let brk: Break | null = null;
  let drag: ScoreOverride | null = null;
  let dkIndex = DK_STOPS.indexOf(64);
  let scaleOn = true;
  let stressCache: { on: StressSummary[]; off: StressSummary[] } | null = null;

  const cards = bodies.slice(1).map((b) => b.parentElement as HTMLElement);
  const grid = cards[0].parentElement as HTMLElement;

  // ---- the banner -------------------------------------------------------------
  const equation = h("div", { class: "equation", role: "img" });
  const chips = h(
    "div",
    { class: "term-chips" },
    ...CHIPS.map((c) => {
      const tex = h("span", { class: `chip-tex term-${c.term}` });
      katex.render(c.tex, tex, KATEX_OPTS);
      return h("span", { class: "chip", tabindex: 0, "data-term": c.term }, tex, h("b", {}, c.name), h("span", { class: "chip-gloss" }, c.gloss));
    }),
  );
  const breakButtons = (Object.keys(BREAK_LABEL) as Break[]).map((b) => {
    const btn = h("button", { type: "button", "aria-pressed": "false" }, BREAK_LABEL[b]);
    btn.addEventListener("click", () => {
      brk = brk === b ? null : b;
      render();
    });
    return { b, btn };
  });
  const breakNote = h("p", { class: "break-note" });
  const banner = h(
    "article",
    { class: "panel panel-banner" },
    equation,
    chips,
    h("div", { class: "break-row" }, h("span", { class: "break-label" }, "Break the math:"), ...breakButtons.map((x) => x.btn)),
    breakNote,
  );
  grid.insertBefore(banner, cards[0]);

  // hover-linking, both ways
  const link = (terms: Term[] | null) => {
    banner.querySelectorAll(".is-linked").forEach((el) => el.classList.remove("is-linked"));
    cards.forEach((c) => c.classList.remove("is-linked"));
    if (!terms) return;
    for (const t of terms) {
      banner.querySelectorAll(`.equation .term-${t}, .chip[data-term="${t}"]`).forEach((el) => el.classList.add("is-linked"));
      CARD_TERMS.forEach((ts, i) => ts.includes(t) && cards[i].classList.add("is-linked"));
    }
  };
  const termAt = (el: EventTarget | null): Term | null => {
    const hit = (el as Element | null)?.closest?.('[class*="term-"], [data-term]');
    if (!hit) return null;
    const d = (hit as HTMLElement).dataset?.term;
    if (d) return d as Term;
    const cls = [...hit.classList].find((c) => c.startsWith("term-"));
    return cls ? (cls.slice(5) as Term) : null;
  };
  for (const zone of [equation, chips]) {
    zone.addEventListener("mouseover", (e) => {
      const t = termAt(e.target);
      link(t ? [t] : null);
    });
    zone.addEventListener("mouseleave", () => link(null));
    zone.addEventListener("focusin", (e) => {
      const t = termAt(e.target);
      link(t ? [t] : null);
    });
    zone.addEventListener("focusout", () => link(null));
  }
  cards.forEach((c, i) => {
    c.dataset.terms = CARD_TERMS[i].join(" ");
    c.addEventListener("mouseenter", () => link(CARD_TERMS[i]));
    c.addEventListener("mouseleave", () => link(null));
  });

  // card headings, colored as the banner
  const heads: [string, string][] = [
    ["1. Match", "Q K^{\\top}"],
    ["2. Scale", "\\div\\sqrt{d_k}"],
    ["3. Normalize", "\\mathrm{softmax}"],
    ["4. Mix", "\\times V"],
  ];
  cards.forEach((c, i) => {
    const h2 = c.querySelector("h2")!;
    const tex = h("span", { class: "head-tex" });
    katex.render(
      [
        `${T("q", "Q")}\\,${T("k", "K^{\\top}")}`,
        `\\div${T("scale", "\\sqrt{d_k}")}`,
        T("softmax", "\\mathrm{softmax}"),
        `\\times\\,${T("v", "V")}`,
      ][i],
      tex,
      KATEX_OPTS,
    );
    h2.replaceChildren(heads[i][0], " ", tex);
  });

  // ---- 1. match -----------------------------------------------------------------
  const compass = s("svg", { class: "compass", viewBox: "0 0 260 230", role: "img" });
  const matchText = h("p", { class: "card-text" });
  const heat = s("svg", { class: "heat", role: "img" });
  const heatNote = h("p", { class: "card-note" });
  bodies[1].append(
    h("p", { class: "card-lede" }, "The target's query q and every key k, in the plane (exact: dₖ = 2). Click a key."),
    compass,
    matchText,
    h("h3", {}, "Every query against every key: S = Q Kᵀ"),
    heat,
    heatNote,
  );

  // ---- 2. scale -----------------------------------------------------------------
  const scaleText = h("p", { class: "card-text" });
  const dkInput = h("input", { type: "range", min: 0, max: DK_STOPS.length - 1, step: 1, "aria-label": "Key dimension d_k" });
  const dkOut = h("output", { class: "dk-out" });
  const scaleBox = h("input", { type: "checkbox" });
  const chartTop = s("svg", { class: "stress-chart", viewBox: "0 0 280 108", role: "img" });
  const chartEnt = s("svg", { class: "stress-chart", viewBox: "0 0 280 122", role: "img" });
  const stressText = h("p", { class: "card-text" });
  dkInput.addEventListener("input", () => {
    dkIndex = Number(dkInput.value);
    renderStress();
  });
  scaleBox.addEventListener("change", () => {
    scaleOn = scaleBox.checked;
    renderStress();
  });
  bodies[2].append(
    h("h3", {}, "In the trained model"),
    scaleText,
    h(
      "div",
      { class: "stress" },
      h("p", { class: "stress-tag" }, "Stress test: random vectors, not the trained model"),
      h(
        "p",
        { class: "card-note" },
        `One random query and ${STRESS_TOKENS} random keys with dₖ components each, ${STRESS_TRIALS} draws per setting.`,
      ),
      h("label", { class: "dk-row" }, h("span", {}, "dₖ"), dkInput, dkOut),
      h("label", { class: "check-row" }, scaleBox, " Divide the scores by √dₖ"),
      h("h3", {}, "Median top weight"),
      chartTop,
      h("h3", {}, "Mean entropy of the weights"),
      chartEnt,
      stressText,
    ),
  );

  // ---- 3. normalize -------------------------------------------------------------
  const bars = s("svg", { class: "wbars", viewBox: "0 0 280 150", role: "img" });
  const sumText = h("p", { class: "card-text" });
  const dragLabel = h("span", { class: "drag-label" });
  const dragInput = h("input", { type: "range", step: 0.01 });
  const dragOut = h("output", { class: "drag-out" });
  const dragReset = h("button", { type: "button" }, "Reset");
  dragInput.addEventListener("input", () => {
    drag = { key: keyOf(store.get()), value: Number(dragInput.value) };
    render();
  });
  dragReset.addEventListener("click", () => {
    drag = null;
    render();
  });
  bodies[3].append(
    h("p", { class: "card-lede" }, "The softmax turns the target's scores into weights. Click a bar to select its key."),
    bars,
    sumText,
    h("div", { class: "drag" }, dragLabel, h("div", { class: "drag-row" }, dragInput, dragOut, dragReset)),
  );

  // ---- 4. mix -------------------------------------------------------------------
  const vplane = s("svg", { class: "vplane", viewBox: "0 0 260 200", role: "img" });
  const mixText = h("p", { class: "card-text mix-text" });
  const probs = h("div", { class: "probs" });
  const verdict = h("p", { class: "card-text" });
  bodies[4].append(
    h("p", { class: "card-lede mix-lede" }),
    vplane,
    mixText,
    h("h3", {}, "Prediction for the target"),
    probs,
    verdict,
  );

  // ---- rendering ----------------------------------------------------------------

  const select = (j: number) => {
    const ex = example(store.get());
    store.set({ token: j === ex.target ? null : j });
  };

  function renderMatch(d: Domain, ex: Example, p: PipelineTrace, j: number): void {
    const t = ex.target;
    const { Q, K, S } = p.full;
    const q = Q[t];
    const R = Math.max(norm(q), ...K.map(norm)) || 1;
    const [cx, cy, Rpx] = [130, 115, 98];
    const px = (v: Vector) => [cx + (v[0] / R) * Rpx, cy - (v[1] / R) * Rpx] as const;
    compass.replaceChildren(
      s(
        "defs",
        {},
        ...(["q", "k", "ksel"] as const).map((c) =>
          s("marker", { id: `a2-head-${c}`, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, s("path", { d: "M0 0L10 5L0 10z", class: `head-${c}` })),
        ),
      ),
      s("line", { x1: cx - Rpx - 8, y1: cy, x2: cx + Rpx + 8, y2: cy, class: "axis" }),
      s("line", { x1: cx, y1: cy - Rpx - 8, x2: cx, y2: cy + Rpx + 8, class: "axis" }),
    );
    const top = new Set(topTokens(S[t], 3));
    const kj = K[j];
    // the selected key's projection onto q: score = |q| × that length
    const u = q.map((v) => v / (norm(q) || 1));
    const proj = kj[0] * u[0] + kj[1] * u[1];
    const foot = px([u[0] * proj, u[1] * proj]);
    const tip = px(kj);
    compass.append(
      s("line", { x1: tip[0], y1: tip[1], x2: foot[0], y2: foot[1], class: "proj-drop" }),
      s("line", { x1: cx, y1: cy, x2: foot[0], y2: foot[1], class: "proj" }),
    );
    K.forEach((k, i) => {
      if (i === j) return;
      const [x, y] = px(k);
      compass.append(s("line", { x1: cx, y1: cy, x2: x, y2: y, class: "vec vec-k", "marker-end": "url(#a2-head-k)" }));
    });
    const [qx, qy] = px(q);
    compass.append(
      s("line", { x1: cx, y1: cy, x2: tip[0], y2: tip[1], class: "vec vec-ksel", "marker-end": "url(#a2-head-ksel)" }),
      s("line", { x1: cx, y1: cy, x2: qx, y2: qy, class: "vec vec-q", "marker-end": "url(#a2-head-q)" }),
    );
    const place = labelPlacer(cx, cy);
    const qa = place(qx, qy);
    compass.append(svgSub("q", t + 1, { x: qa.x, y: qa.y, class: "vlabel vlabel-q", "text-anchor": "middle" }));
    const labelled = [j, ...[...top].filter((i) => i !== j)];
    for (const i of labelled) {
      const [x, y] = px(K[i]);
      const at = place(x, y);
      compass.append(svgSub("k", i + 1, { x: at.x, y: at.y, class: `vlabel ${i === j ? "vlabel-ksel" : "vlabel-k"}`, "text-anchor": "middle" }));
    }
    K.forEach((k, i) => {
      const [x, y] = px(k);
      const hit = s("circle", { cx: x, cy: y, r: 9, class: "hit", tabindex: -1 }, s("title", {}, `${tokenDesc(d, ex, i)}: score ${fmt(S[t][i])}`));
      hit.addEventListener("click", () => select(i));
      compass.append(hit);
    });
    compass.setAttribute("aria-label", `Query of ${tokenDesc(d, ex, t)} and the ${d.n} keys in the plane; selected key ${j + 1}.`);

    const nq = norm(q);
    const nk = norm(kj);
    const cos = nq && nk ? (q[0] * kj[0] + q[1] * kj[1]) / (nq * nk) : 0;
    const theta = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
    matchText.replaceChildren(
      sub("q", t + 1, "c-q"),
      " · ",
      sub("k", j + 1, "c-k"),
      ` = |q| |k| cos θ = ${fmt(nq)} × ${fmt(nk)} × cos ${theta.toFixed(0)}° = `,
      h("b", {}, fmt(S[t][j])),
      `. Key ${j + 1} is ${tokenDesc(d, ex, j)}${j === t ? ", the target's own key" : ""}.`,
    );

    // the score matrix
    const n = d.n;
    const c = Math.floor(Math.min(15, 250 / n));
    const off = 16;
    const W = off + n * c + 2;
    heat.setAttribute("viewBox", `0 0 ${W} ${W}`);
    heat.style.maxWidth = `${W}px`;
    const peak = Math.max(...S.flat().map(Math.abs)) || 1;
    heat.replaceChildren(
      s("text", { x: off + (n * c) / 2, y: 10, class: "axis-label", "text-anchor": "middle" }, "keys →"),
      s("text", { x: 10, y: off + (n * c) / 2, class: "axis-label", "text-anchor": "middle", transform: `rotate(-90 10 ${off + (n * c) / 2})` }, "queries →"),
    );
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) {
        const v = S[a][b];
        const cell = s(
          "rect",
          { x: off + b * c, y: off + a * c, width: c - 1, height: c - 1, class: v >= 0 ? "cell-pos" : "cell-neg", style: `opacity:${(0.08 + 0.92 * (Math.abs(v) / peak)).toFixed(3)}` },
          s("title", {}, `query ${a + 1} · key ${b + 1} = ${fmt(v)}`),
        );
        cell.addEventListener("click", () => select(b));
        heat.append(cell);
      }
    }
    heat.append(
      s("rect", { x: off - 1, y: off + t * c - 1, width: n * c + 1, height: c + 1, class: "row-mark" }),
      s("rect", { x: off + j * c - 1, y: off - 1, width: c + 1, height: n * c + 1, class: "col-mark" }),
    );
    heat.setAttribute("aria-label", `Score matrix, ${n} by ${n}. The target's row is outlined; the selected key's column is marked.`);
    heatNote.textContent = `Violet: positive, slate: negative, darker for larger. The target's row (query ${t + 1}) is outlined in ink; the selected key's column with a dashed line. Hover a cell for its value.`;
  }

  function renderScale(d: Domain, ex: Example, p: PipelineTrace): void {
    const t = ex.target;
    const unscaled = softmax(p.full.S[t]);
    const scaled = p.full.alpha[t];
    const top = argmax(scaled);
    const rt = Math.sqrt(d.d_k);
    scaleText.replaceChildren(
      `Here dₖ = ${d.d_k}, so the scores are divided by √${d.d_k} = ${rt.toFixed(2)}. The top weight (${tokenDesc(d, ex, top)}) is `,
      h("b", {}, pct(scaled[top])),
      " with the scale and ",
      h("b", {}, pct(unscaled[top])),
      ` without it. At dₖ = ${d.d_k} the scale is a small correction; it matters when dₖ is large:`,
    );
  }

  function lineChart(svg: SVGSVGElement, on: number[], off: number[], ymax: number, ticks: [number, string][], xAxis: boolean): void {
    const [l, r, top, bot] = [30, 228, 8, xAxis ? 104 : 96];
    const xs = DK_STOPS.map((_, i) => l + (i / (DK_STOPS.length - 1)) * (r - l));
    const y = (v: number) => bot - (v / ymax) * (bot - top);
    const path = (vals: number[]) => vals.map((v, i) => `${i ? "L" : "M"}${xs[i].toFixed(1)} ${y(v).toFixed(1)}`).join("");
    svg.replaceChildren(
      ...ticks.flatMap(([v, label]) => [
        s("line", { x1: l, x2: r, y1: y(v), y2: y(v), class: "grid" }),
        s("text", { x: l - 4, y: y(v) + 3, class: "tick", "text-anchor": "end" }, label),
      ]),
      s("line", { x1: xs[dkIndex], x2: xs[dkIndex], y1: top, y2: bot, class: "now" }),
      s("path", { d: path(off), class: `series series-off${scaleOn ? "" : " is-active"}` }),
      s("path", { d: path(on), class: `series series-on${scaleOn ? " is-active" : ""}` }),
      s("text", { x: r + 5, y: y(on[on.length - 1]) + 3, class: "end-label" }, "÷√dₖ"),
      s("text", { x: r + 5, y: y(off[off.length - 1]) + 3, class: "end-label" }, "no scale"),
      s("circle", { cx: xs[dkIndex], cy: y((scaleOn ? on : off)[dkIndex]), r: 4, class: "now-dot" }),
    );
    if (xAxis) {
      DK_STOPS.forEach((dk, i) => {
        if (i % 2 === 0) svg.append(s("text", { x: xs[i], y: bot + 12, class: "tick", "text-anchor": "middle" }, String(dk)));
      });
      svg.setAttribute("viewBox", `0 0 280 ${bot + 16}`);
    }
  }

  function renderStress(): void {
    if (!stressCache) {
      stressCache = {
        on: DK_STOPS.map((dk) => stressSummary(dk, true)),
        off: DK_STOPS.map((dk) => stressSummary(dk, false)),
      };
    }
    const { on, off } = stressCache;
    const dk = DK_STOPS[dkIndex];
    dkInput.value = String(dkIndex);
    dkInput.setAttribute("aria-valuetext", `d_k = ${dk}`);
    dkOut.textContent = `${dk} (√dₖ = ${Number.isInteger(Math.sqrt(dk)) ? Math.sqrt(dk) : Math.sqrt(dk).toFixed(1)})`;
    scaleBox.checked = scaleOn;
    const hmax = Math.log2(STRESS_TOKENS);
    lineChart(chartTop, on.map((r) => r.medianMaxWeight), off.map((r) => r.medianMaxWeight), 1, [[0, "0"], [0.5, "0.5"], [1, "1"]], false);
    lineChart(chartEnt, on.map((r) => r.meanEntropyBits), off.map((r) => r.meanEntropyBits), hmax, [[0, "0"], [hmax, hmax.toFixed(1)]], true);
    chartTop.setAttribute("aria-label", "Median top weight against d_k, with and without the scale.");
    chartEnt.setAttribute("aria-label", `Mean entropy in bits against d_k, with and without the scale; ${hmax.toFixed(2)} bits is uniform.`);
    const cur = (scaleOn ? on : off)[dkIndex];
    stressText.replaceChildren(
      `At dₖ = ${dk} ${scaleOn ? "with" : "without"} the scale, the median top weight is `,
      h("b", {}, cur.medianMaxWeight.toFixed(2)),
      " and the mean entropy ",
      h("b", {}, `${cur.meanEntropyBits.toFixed(2)} bits`),
      ` (${hmax.toFixed(2)} is uniform, 0 is all weight on one key). `,
      scaleOn
        ? "Divided by √dₖ, the scores keep the same spread at every dₖ."
        : "Unscaled, the scores spread as √dₖ, and the softmax puts nearly all the weight on one key, where its gradient vanishes.",
    );
  }

  function renderNormalize(d: Domain, ex: Example, p: PipelineTrace, j: number, base: PipelineTrace): void {
    const t = ex.target;
    const w = p.weights;
    const n = d.n;
    const [l, r, top, bot] = [4, 276, 16, 128];
    const bw = (r - l) / n;
    const lo = Math.min(0, ...w);
    const tickY = lo < 0 ? bot + 24 : bot + 12; // below any negative bar's value label
    bars.setAttribute("viewBox", `0 0 280 ${tickY + 6}`);
    const hi = Math.max(0, ...w) || 1;
    const y = (v: number) => bot - ((v - lo) / (hi - lo)) * (bot - top);
    bars.replaceChildren(s("line", { x1: l, x2: r, y1: y(0), y2: y(0), class: "axis" }));
    const labelled = new Set(topTokens(w.map(Math.abs), 3));
    w.forEach((v, i) => {
      const x = l + i * bw + 1;
      const y0 = y(Math.max(0, v));
      const hgt = Math.max(1, Math.abs(y(v) - y(0)));
      const g = s("g", { class: `wbar${i === j ? " is-selected" : ""}` });
      g.append(
        s("rect", { x, y: y0, width: bw - 2, height: hgt, rx: 2, class: v >= 0 ? "bar-pos" : "bar-neg" }),
        s("rect", { x: x - 1, y: top - 14, width: bw, height: tickY - top + 18, class: "hit" }, s("title", {}, `${tokenDesc(d, ex, i)}: weight ${fmt(v, 3)}`)),
        s("text", { x: x + (bw - 2) / 2, y: tickY, class: `tick${i === t ? " is-target" : ""}`, "text-anchor": "middle" }, String(i + 1)),
      );
      if (labelled.has(i) && Math.abs(v) >= 0.005)
        g.append(s("text", { x: x + (bw - 2) / 2, y: (v >= 0 ? y0 : y(v)) + (v >= 0 ? -4 : 11), class: "value", "text-anchor": "middle" }, brk === "no_softmax" ? fmt(v, 1) : pct(v)));
      g.addEventListener("click", () => select(i));
      bars.append(g);
    });
    bars.setAttribute("aria-label", `Weights onto the target for the ${n} ${tokenNoun(d)}s; the selected key is ${j + 1}.`);
    const sum = w.reduce((a, b) => a + b, 0);
    sumText.replaceChildren(
      "Σ weights = ",
      h("b", {}, fmt(sum)),
      brk === "no_softmax" ? ": without the softmax, not a distribution." : ". The target's own bar is numbered in bold.",
    );

    // the drag control, on the selected key's logit
    const baseLogit = base.logits[j];
    const span = Math.max(...base.logits) - Math.min(...base.logits);
    const pad = Math.max(3, span);
    dragInput.min = (Math.min(...base.logits) - pad).toFixed(2);
    dragInput.max = (Math.max(...base.logits) + pad).toFixed(2);
    dragInput.value = String(p.logits[j]);
    dragInput.setAttribute("aria-label", `Score of key ${j + 1} fed to the softmax`);
    dragLabel.replaceChildren(
      `Drag the score of key ${j + 1} (${tokenDesc(d, ex, j)}), `,
      brk === "no_scale" ? "unscaled" : "after the scale",
      ":",
    );
    dragOut.textContent = `${fmt(p.logits[j])} → ${brk === "no_softmax" ? fmt(w[j]) : pct(w[j])}`;
    dragReset.disabled = !drag;
    dragReset.title = drag ? `Back to ${fmt(baseLogit)}` : "";
  }

  function renderMix(d: Domain, ex: Example, p: PipelineTrace, j: number, base: PipelineTrace): void {
    const t = ex.target;
    const useK = brk === "k_for_v";
    const rows = p.rows;
    const w = p.weights;
    const role = useK ? "k" : "v";
    (bodies[4].querySelector(".mix-lede") as HTMLElement).textContent =
      brk === "k_for_v"
        ? "Broken: each token's key k stands in for its value. The output z is the weighted sum of the keys."
        : brk === "no_softmax"
          ? "Broken: the weights no longer sum to 1, so z is no longer an average of the values and can land far outside them. Hollow dots have negative weight."
          : "Each token's value v, in the plane (exact: dᵥ = 2). The output z is their weighted sum: the dots' centre of mass, sized by weight.";
    const wmax = Math.max(1, ...w.map(Math.abs)); // dot sizes relative to 1, or to the largest when unnormalized
    const pts = [...rows, p.z];
    const R = Math.max(...pts.map(norm)) || 1;
    const [cx, cy, Rpx] = [130, 100, 84];
    const px = (v: Vector) => [cx + (v[0] / R) * Rpx, cy - (v[1] / R) * Rpx] as const;
    vplane.replaceChildren(
      s("line", { x1: cx - Rpx - 8, y1: cy, x2: cx + Rpx + 8, y2: cy, class: "axis" }),
      s("line", { x1: cx, y1: cy - Rpx - 8, x2: cx, y2: cy + Rpx + 8, class: "axis" }),
    );
    const top = topTokens(w.map(Math.abs), 3);
    const [zx, zy] = px(p.z);
    for (const i of top) {
      const [x, y] = px(rows[i]);
      vplane.append(s("line", { x1: x, y1: y, x2: zx, y2: zy, class: "pull", style: `opacity:${Math.min(1, 0.25 + Math.abs(w[i])).toFixed(2)}` }));
    }
    const order = w.map((_, i) => i).sort((a, b) => Math.abs(w[a]) - Math.abs(w[b]));
    for (const i of order) {
      const [x, y] = px(rows[i]);
      const r = 2.5 + 9 * Math.sqrt(Math.abs(w[i]) / wmax);
      const dot = s(
        "circle",
        { cx: x, cy: y, r, class: `vdot vdot-${role}${w[i] < 0 ? " is-neg" : ""}${i === j ? " is-selected" : ""}` },
        s("title", {}, `${tokenDesc(d, ex, i)}: ${useK ? "k" : "v"} = (${fmt(rows[i][0])}, ${fmt(rows[i][1])}), weight ${fmt(w[i], 3)}`),
      );
      dot.addEventListener("click", () => select(i));
      vplane.append(dot);
    }
    // labels last, so none is hidden under a dot; z first, then the selected key, then the top weights
    const place = labelPlacer(cx, cy);
    const zl = place(zx, zy, 20);
    vplane.append(s("circle", { cx: zx, cy: zy, r: 6, class: "zmark" }), s("text", { x: zl.x, y: zl.y, class: "vlabel vlabel-z", "text-anchor": "middle" }, "z"));
    for (const i of [j, ...top.filter((i) => i !== j)]) {
      const [x, y] = px(rows[i]);
      const at = place(x, y, 6 + 9 * Math.sqrt(Math.abs(w[i]) / wmax) + 6);
      vplane.append(svgSub(useK ? "k" : "v", i + 1, { x: at.x, y: at.y, class: `vlabel vlabel-${role}`, "text-anchor": "middle" }));
    }
    vplane.setAttribute("aria-label", `${useK ? "Keys" : "Values"} of the ${d.n} ${tokenNoun(d)}s in the plane, and their weighted sum z.`);

    const terms = topTokens(w.map(Math.abs), 3).filter((i) => Math.abs(w[i]) >= 0.005);
    const rest = w.length - terms.length;
    mixText.replaceChildren(
      sub("z", t + 1),
      " = ",
      ...terms.flatMap((i, k) => [k ? (w[i] < 0 ? " − " : " + ") : w[i] < 0 ? "−" : "", `${Math.abs(w[i]).toFixed(2)}·`, sub(useK ? "k" : "v", i + 1, `c-${role}`)]),
      rest ? ` + … (${rest} more)` : "",
      ` = (${fmt(p.z[0])}, ${fmt(p.z[1])})`,
    );

    const pred = argmax(p.probs);
    probs.replaceChildren(
      ...d.classes.map((name, c) =>
        h(
          "div",
          { class: `prow${c === pred ? " is-pred" : ""}` },
          h("span", { class: "plabel" }, name, c === ex.label ? h("span", { class: "truth" }, " (true)") : null),
          h("span", { class: "hbar hbar-prob", "aria-hidden": "true" }, h("span", { style: `width:${(100 * p.probs[c]).toFixed(1)}%` })),
          h("span", { class: "wval" }, pct(p.probs[c])),
        ),
      ),
    );
    const right = pred === ex.label;
    const changed = brk || drag;
    const bpred = argmax(base.probs);
    verdict.replaceChildren(
      "→ ",
      h("b", {}, d.classes[pred]),
      ` ${pct(p.probs[pred])} `,
      h("span", { class: `verdict ${right ? "is-right" : "is-wrong"}` }, right ? "✓ right" : `✗ wrong (it is ${d.classes[ex.label]})`),
      changed ? `. Unchanged model: ${d.classes[bpred]} ${pct(base.probs[bpred])}.` : "",
    );
  }

  function render(): void {
    const st = store.get();
    const d = dom(st);
    const ex = example(st);
    const j = keyOf(st);
    if (drag && drag.key !== j) drag = null;
    const params = d.params.attention;
    const base = pipeline(params, ex.X, ex.target, brk, null);
    const p = drag ? pipeline(params, ex.X, ex.target, brk, drag) : base;
    const plain = brk || drag ? pipeline(params, ex.X, ex.target, null, null) : p;

    katex.render(equationTex(brk), equation, KATEX_OPTS);
    equation.setAttribute("aria-label", "Attention of Q, K, V equals softmax of Q K transpose over root d k, times V" + (brk ? `, with ${BREAK_LABEL[brk].toLowerCase()}` : ""));
    for (const { b, btn } of breakButtons) btn.setAttribute("aria-pressed", String(brk === b));
    breakNote.textContent = brk ? BREAK_WHAT[brk] : "Each toggle removes one piece of the formula and recomputes every card below.";
    banner.classList.toggle("is-broken", brk !== null);

    renderMatch(d, ex, p, j);
    renderScale(d, ex, p);
    renderNormalize(d, ex, p, j, base);
    renderMix(d, ex, p, j, plain);
    stream.setArcSource(2, () => (brk === "no_softmax" ? null : p.weights));
  }

  let shownStress = false;
  store.subscribe((st, prev) => {
    if (st.domain !== prev.domain || st.example !== prev.example) drag = null;
    render();
    if (st.act === 2 && !shownStress) {
      renderStress();
      shownStress = true;
    }
  });
  render();
  if (store.get().act === 2) {
    renderStress();
    shownStress = true;
  }
}
