// Act 3 — what is learned (PLAN.md §5.4).
//
// Parameters: W_Q, W_K, W_V as editable grids, with provenance, Load
// pre-trained / Load random / Restore, and one full-batch gradient step at a
// three-stop learning rate. Transformation: X W → Q, K, V and the Q/K plane,
// recomputed live, with the target's prediction. Proof: Next example (W
// unchanged, α recomputed) and Shuffle tokens (α and z permute with the
// tokens; the prediction holds).
//
// Each domain keeps its own working weights for the session (model/act3.ts);
// Acts 1 and 2 always show the pre-trained model. Every number is computed.

import katex from "katex";
import {
  derangement,
  describeProvenance,
  edit,
  loss,
  MATRICES,
  params,
  pretrained,
  random,
  restore,
  retouch,
  scaleMatrix,
  shuffleProof,
  takeStep,
  type MatrixName,
  type ShuffleProof,
  type Weights,
} from "../model/act3";
import { attentionTrace, type AttentionTrace } from "../model/attention";
import { argmax, topTokens } from "../model/context";
import { currentExample } from "../model/target";
import type { Domain, Example, Matrix, Vector } from "../model/types";
import { DOMAIN_IDS, type Cause, type State, type Store } from "../state";
import { fmt, h, s, sub } from "./dom";
import type { Stream } from "./stream";
import { labelPlacer, svgSub } from "./svg";
import { tokenDesc, tokenNoun, tokenNouns } from "./tokens/names";

const ROLE_OF: Record<MatrixName, "q" | "k" | "v"> = { W_Q: "q", W_K: "k", W_V: "v" };
const TEX_OF: Record<MatrixName, string> = { W_Q: "W_Q", W_K: "W_K", W_V: "W_V" };
const KATEX_OPTS = { throwOnError: false, strict: "ignore" as const, trust: (c: { command: string }) => c.command === "\\htmlClass" };
const STEP_KEY = 0.1; // arrow-key nudge of a weight; Shift for 1

function pct(x: number): string {
  const p = 100 * x;
  return p > 0 && p < 0.5 ? "<1%" : `${p.toFixed(0)}%`;
}

function tex(el: HTMLElement, src: string): HTMLElement {
  katex.render(src, el, KATEX_OPTS);
  return el;
}

/** Cell fill for a signed value: the role's hue, solid when positive, hatched when negative. */
function cellBackground(role: string, v: number, peak: number): string {
  const a = Math.round(8 + 50 * Math.min(1, Math.abs(v) / (peak || 1)));
  const c = `color-mix(in oklch, var(--${role}) ${a}%, transparent)`;
  return v >= 0 ? c : `repeating-linear-gradient(135deg, ${c} 0 3px, transparent 3px 6px)`;
}

const maxAbs = (M: Matrix) => Math.max(...M.flat().map(Math.abs));
const tiny = (x: number) => (x === 0 ? "exactly 0" : x.toExponential(0));

export function mountAct3(bodies: HTMLElement[], store: Store, domains: Map<string, Domain>, stream: Stream): void {
  const dom = (st: State) => domains.get(st.domain)!;
  const example = (st: State) => currentExample(dom(st), st);

  const weights = new Map<string, Weights>();
  const W = (d: Domain) => {
    if (!weights.has(d.id)) weights.set(d.id, pretrained(d));
    return weights.get(d.id)!;
  };
  let lrIndex = 0;
  let lastCell: string | null = null; // consecutive changes to one cell count as one edit
  let selCell: { m: MatrixName; i: number; j: number } = { m: "W_Q", i: 0, j: 0 };
  let stepReport: { before: number; after: number; lr: number } | null = null;
  let shuffleSeed = 0;
  let shuffle: ShuffleProof | null = null;
  let lastProof: { domain: string; example: number; W: string } | null = null;

  const panels = bodies.map((b) => b.parentElement as HTMLElement);
  panels.forEach((p, i) => p.classList.add(`act3-${["stream", "params", "transform", "proof"][i]}`));

  const setWeights = (d: Domain, w: Weights) => {
    weights.set(d.id, w);
    render();
  };

  // ---- parameters -------------------------------------------------------------
  const prov = h("p", { class: "provenance" });
  const elsewhere = h("p", { class: "card-note" }, "Acts 1 and 2 keep showing the pre-trained model; these weights are used only here.");
  const loadPre = h("button", { type: "button" }, "Load pre-trained");
  const loadRand = h("button", { type: "button" });
  const restoreBtn = h("button", { type: "button" }, "Restore");
  const grids = h("div", { class: "wgrids" });
  const cellLabel = h("span", { class: "cell-label" });
  const cellSlider = h("input", { type: "range", step: 0.01 });
  const cellOut = h("output", { class: "cell-out" });
  const lrGroup = h("div", { class: "lr-group", role: "radiogroup", "aria-label": "Learning rate" });
  const stepBtn = h("button", { type: "button", class: "step-btn" }, "Step");
  const lossText = h("p", { class: "card-text loss-text" });
  const hint = h("p", { class: "card-note" });
  bodies[1].append(
    h("p", { class: "card-lede" }, "Only these three small matrices are stored. Click a cell and type, use ↑/↓ (Shift for steps of 1), or drag the slider."),
    prov,
    elsewhere,
    h("div", { class: "btn-row" }, loadPre, loadRand, restoreBtn),
    grids,
    h("label", { class: "cell-row" }, cellLabel, cellSlider, cellOut),
    h("h3", {}, "One gradient step"),
    h("p", { class: "card-note" }, "On a fixed batch of training examples, with the readout held fixed: W ← W − η ∇L."),
    h("div", { class: "step-row" }, h("span", {}, "η"), lrGroup, stepBtn),
    lossText,
    hint,
  );
  loadPre.addEventListener("click", () => {
    const d = dom(store.get());
    lastCell = null;
    stepReport = null;
    setWeights(d, pretrained(d));
  });
  loadRand.addEventListener("click", () => {
    const d = dom(store.get());
    lastCell = null;
    stepReport = null;
    setWeights(d, random(d));
  });
  restoreBtn.addEventListener("click", () => {
    const d = dom(store.get());
    lastCell = null;
    stepReport = null;
    setWeights(d, restore(W(d)));
  });
  stepBtn.addEventListener("click", () => {
    const d = dom(store.get());
    const lr = d.step.lr[lrIndex];
    const r = takeStep(d, W(d), lr);
    lastCell = null;
    stepReport = { before: r.before, after: r.after, lr };
    setWeights(d, r.next);
  });

  const setCell = (m: MatrixName, i: number, j: number, v: number) => {
    const d = dom(store.get());
    const key = `${d.id}/${m}/${i}/${j}`;
    const w = W(d);
    stepReport = null;
    setWeights(d, lastCell === key ? retouch(w, m, i, j, v) : edit(w, m, i, j, v));
    lastCell = key;
  };
  cellSlider.addEventListener("input", () => setCell(selCell.m, selCell.i, selCell.j, Number(cellSlider.value)));

  let gridFor: string | null = null;
  let inputs: Record<MatrixName, HTMLInputElement[][]> | null = null;

  function buildGrids(d: Domain): void {
    gridFor = d.id;
    const made = {} as Record<MatrixName, HTMLInputElement[][]>;
    grids.replaceChildren(
      ...MATRICES.map((m) => {
        const role = ROLE_OF[m];
        const rows = Array.from({ length: d.d }, (_, i) =>
          Array.from({ length: d.d_k }, (_, j) => {
            const inp = h("input", { type: "text", inputmode: "decimal", class: "wcell", "aria-label": `${m} row ${i + 1} column ${j + 1}`, spellcheck: "false" });
            inp.addEventListener("focus", () => {
              selCell = { m, i, j };
              renderParams(dom(store.get()));
            });
            inp.addEventListener("change", () => {
              const v = Number(inp.value.trim().replaceAll("−", "-"));
              if (Number.isFinite(v)) setCell(m, i, j, v);
              else renderParams(dom(store.get()));
            });
            inp.addEventListener("keydown", (e) => {
              if (e.key === "ArrowUp" || e.key === "ArrowDown") {
                e.preventDefault();
                const cur = W(dom(store.get())).W[m][i][j];
                const dv = (e.shiftKey ? 1 : STEP_KEY) * (e.key === "ArrowUp" ? 1 : -1);
                setCell(m, i, j, Math.round((cur + dv) * 1000) / 1000);
              } else if (e.key === "Enter") inp.blur();
            });
            return inp;
          }),
        );
        made[m] = rows;
        const scaleBtn = (f: number, label: string, what: string) => {
          const b = h("button", { type: "button", class: "wscale", "aria-label": `${what} ${m}`, title: `${what} every cell of ${m} (one edit)` }, label);
          b.addEventListener("click", () => {
            const dd = dom(store.get());
            lastCell = null;
            stepReport = null;
            setWeights(dd, scaleMatrix(W(dd), m, f));
          });
          return b;
        };
        return h(
          "div",
          { class: `wgrid wgrid-${role}` },
          tex(h("div", { class: "wgrid-title" }), `\\htmlClass{term-${role}}{${TEX_OF[m]}}`),
          h("div", { class: "wgrid-dim" }, `${d.d}×${d.d_k}`),
          h("div", { class: "wscale-row" }, scaleBtn(0, "×0", "Zero"), scaleBtn(2, "×2", "Double")),
          h("div", { class: "wgrid-cells", style: `grid-template-columns: repeat(${d.d_k}, 1fr)` }, ...rows.flat()),
        );
      }),
    );
    inputs = made;
    lrGroup.replaceChildren(
      ...d.step.lr.map((lr, k) => {
        const r = h("input", { type: "radio", name: "act3-lr", value: k });
        r.addEventListener("change", () => {
          lrIndex = k;
        });
        return h("label", { class: "lr" }, r, ` ${lr}`);
      }),
    );
  }

  function renderParams(d: Domain): void {
    if (gridFor !== d.id) buildGrids(d);
    const w = W(d);
    prov.replaceChildren(h("span", { class: "padlock", "aria-hidden": "true" }, "◆"), " ", describeProvenance(w.prov));
    elsewhere.hidden = w.prov.kind === "pretrained";
    loadRand.textContent = `Load random (seed ${d.random.seed})`;
    restoreBtn.disabled = w.prov.kind !== "modified" && w.prov.kind !== "stepped";
    restoreBtn.title = restoreBtn.disabled ? "" : `Back to ${describeProvenance(w.origin.prov)}`;
    for (const m of MATRICES) {
      const peak = maxAbs(w.W[m]);
      inputs![m].forEach((row, i) =>
        row.forEach((inp, j) => {
          const v = w.W[m][i][j];
          // never overwrite a value being typed; do show a change made elsewhere (arrow key, slider, step)
          if (document.activeElement !== inp || inp.dataset.v !== String(v)) inp.value = fmt(v);
          inp.dataset.v = String(v);
          inp.style.background = cellBackground(ROLE_OF[m], v, peak);
          inp.classList.toggle("is-selected", selCell.m === m && selCell.i === i && selCell.j === j);
          inp.title = `${m}[${i + 1}, ${j + 1}] = ${v}`;
        }),
      );
    }
    const { m, i, j } = selCell;
    const v = w.W[m][i][j];
    const R = Math.max(2, Math.ceil(1.25 * Math.max(...MATRICES.map((k) => maxAbs(w.origin.W[k])))));
    cellSlider.min = String(-R);
    cellSlider.max = String(R);
    cellSlider.value = String(v);
    cellSlider.setAttribute("aria-label", `${m} row ${i + 1} column ${j + 1}`);
    cellLabel.replaceChildren(sub("W", m.slice(2), `c-${ROLE_OF[m]}`), `[${i + 1}, ${j + 1}]`);
    cellOut.textContent = fmt(v, 3);

    lrGroup.querySelectorAll("input").forEach((r, k) => ((r as HTMLInputElement).checked = k === lrIndex));
    const now = loss(d, w);
    const B = d.step.X.length;
    lossText.replaceChildren(
      ...(stepReport
        ? [`Batch loss (${B} examples), last step at η = ${stepReport.lr}: `, h("b", {}, stepReport.before.toFixed(3)), " → ", h("b", {}, stepReport.after.toFixed(3)), stepReport.after > stepReport.before ? " (up: η is too large here)" : ""]
        : [`Batch loss (${B} examples): `, h("b", {}, now.toFixed(3))]),
      `. Chance is ${Math.log(d.classes.length).toFixed(3)} (ln ${d.classes.length}).`,
    );
    const chance = Math.log(d.classes.length);
    hint.textContent =
      now < 0.05 * chance
        ? "These weights already fit the batch, so a step changes almost nothing. Load random weights, or edit some cells, to watch a step matter."
        : now > chance
          ? `The loss is above chance (${now.toFixed(2)} > ${chance.toFixed(2)}): the readout was trained to read the pre-trained values, so with these weights it is confidently wrong.`
          : "";
  }

  // ---- transformation ------------------------------------------------------------
  const mats = h("div", { class: "mats" });
  const plane = s("svg", { class: "qkplane", viewBox: "0 0 300 240", role: "img" });
  const planeNote = h("p", { class: "card-note" });
  const predHead = h("h3", {}, "The target's prediction with these weights");
  const probs = h("div", { class: "probs" });
  const verdict = h("p", { class: "card-text" });
  bodies[2].append(
    h("p", { class: "card-lede" }, "Each token's embedding x is multiplied by the three matrices. Edit a weight and everything here moves."),
    mats,
    h("h3", {}, "Queries and keys in one plane (exact: dₖ = 2)"),
    plane,
    planeNote,
    predHead,
    probs,
    verdict,
  );

  function heat(M: Matrix, role: string, t: number, sel: number, label: string, cell: number): HTMLElement {
    const n = M.length;
    const m = M[0].length;
    const peak = maxAbs(M);
    const svg = s("svg", { class: "mat", width: m * cell, height: n * cell, viewBox: `0 0 ${m * cell} ${n * cell}`, role: "img", "aria-label": `${label}, ${n} by ${m}` });
    const id = `hatch-${role}`;
    svg.append(
      s(
        "defs",
        {},
        s("pattern", { id, width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, s("rect", { width: 2, height: 4, class: `fill-${role}` })),
      ),
    );
    M.forEach((row, i) =>
      row.forEach((v, j) => {
        const op = (0.12 + 0.88 * Math.min(1, Math.abs(v) / (peak || 1))).toFixed(3);
        svg.append(
          s(
            "rect",
            { x: j * cell, y: i * cell, width: cell - 1, height: cell - 1, fill: v >= 0 ? `var(--${role})` : `url(#${id})`, style: `opacity:${op}` },
            s("title", {}, `${label}[${i + 1}, ${j + 1}] = ${fmt(v, 3)}`),
          ),
        );
      }),
    );
    svg.append(s("rect", { x: -1, y: t * cell - 1, width: m * cell + 1, height: cell + 1, class: "row-mark" }));
    if (sel !== t) svg.append(s("rect", { x: -1, y: sel * cell - 1, width: m * cell + 1, height: cell + 1, class: "col-mark" }));
    return svg as unknown as HTMLElement;
  }

  function renderTransform(d: Domain, ex: Example, tr: AttentionTrace, sel: number): void {
    const t = ex.target;
    const cell = Math.max(6, Math.floor(Math.min(11, 180 / d.n, 170 / d.d)));
    const block = (labelTex: string, M: Matrix, role: string, name: string) =>
      h("figure", { class: "mat-block" }, tex(h("figcaption", {}), labelTex), heat(M, role, t, sel, name, cell));
    mats.replaceChildren(
      h(
        "div",
        { class: "mat-row" },
        block("X", ex.X, "x", "X"),
        h("span", { class: "mat-op" }, "→"),
        block("\\htmlClass{term-q}{Q}", tr.Q, "q", "Q"),
        block("\\htmlClass{term-k}{K}", tr.K, "k", "K"),
        block("\\htmlClass{term-v}{V}", tr.V, "v", "V"),
      ),
      tex(
        h("div", { class: "mat-eq" }),
        "\\htmlClass{term-q}{Q} = X\\htmlClass{term-q}{W_Q},\\quad \\htmlClass{term-k}{K} = X\\htmlClass{term-k}{W_K},\\quad \\htmlClass{term-v}{V} = X\\htmlClass{term-v}{W_V}",
      ),
    );
    mats.setAttribute("title", `${d.n} ${tokenNouns(d)} × d = ${d.d}; Q, K, V are ${d.n} × 2. Outlined: the target's row; dashed: the selected token's. Hatched cells are negative.`);

    // the plane
    const { Q, K } = tr;
    const a = tr.alpha[t];
    const R = Math.max(...Q.map((v) => Math.hypot(...v)), ...K.map((v) => Math.hypot(...v))) || 1;
    const [cx, cy, Rpx] = [150, 120, 100];
    const px = (v: Vector) => [cx + (v[0] / R) * Rpx, cy - (v[1] / R) * Rpx] as const;
    plane.replaceChildren(
      s("line", { x1: cx - Rpx - 8, y1: cy, x2: cx + Rpx + 8, y2: cy, class: "axis" }),
      s("line", { x1: cx, y1: cy - Rpx - 8, x2: cx, y2: cy + Rpx + 8, class: "axis" }),
    );
    const select = (j: number) => store.set({ token: j === t ? null : j });
    Q.forEach((q, i) => {
      if (i === t) return;
      const [x, y] = px(q);
      plane.append(s("circle", { cx: x, cy: y, r: 2.5, class: "qdot" }, s("title", {}, `q${i + 1}: query of ${tokenDesc(d, ex, i)}`)));
    });
    const order = a.map((_, j) => j).sort((i, j) => a[i] - a[j]);
    for (const j of order) {
      const [x, y] = px(K[j]);
      const dot = s(
        "circle",
        { cx: x, cy: y, r: (2.5 + 9 * Math.sqrt(a[j])).toFixed(2), class: `kdot${j === sel ? " is-selected" : ""}` },
        s("title", {}, `k${j + 1}: key of ${tokenDesc(d, ex, j)}; weight onto the target ${pct(a[j])}`),
      );
      dot.addEventListener("click", () => select(j));
      plane.append(dot);
    }
    const [qx, qy] = px(Q[t]);
    plane.append(s("line", { x1: cx, y1: cy, x2: qx, y2: qy, class: "vec vec-q" }), s("circle", { cx: qx, cy: qy, r: 4, class: "qdot qdot-target" }));
    const place = labelPlacer(cx, cy);
    const ql = place(qx, qy);
    plane.append(svgSub("q", t + 1, { x: ql.x, y: ql.y, class: "vlabel vlabel-q", "text-anchor": "middle" }));
    for (const j of [sel, ...topTokens(a, 2).filter((j) => j !== sel)]) {
      const [x, y] = px(K[j]);
      const at = place(x, y, 8 + 9 * Math.sqrt(a[j]));
      plane.append(svgSub("k", j + 1, { x: at.x, y: at.y, class: "vlabel vlabel-k", "text-anchor": "middle" }));
    }
    plane.setAttribute("aria-label", `Every query (small red dots, the target's as an arrow) and every key (teal, sized by its weight onto the target).`);
    planeNote.textContent = "Small red dots: every token's query; the arrow: the target's. Teal: every key, sized by its weight onto the target. A key that points along the target's query wins weight.";

    const pred = argmax(tr.probs);
    probs.replaceChildren(
      ...d.classes.map((name, c) =>
        h(
          "div",
          { class: `prow${c === pred ? " is-pred" : ""}` },
          h("span", { class: "plabel" }, name, c === ex.label ? h("span", { class: "truth" }, " (true)") : null),
          h("span", { class: "hbar hbar-prob", "aria-hidden": "true" }, h("span", { style: `width:${(100 * tr.probs[c]).toFixed(1)}%` })),
          h("span", { class: "wval" }, pct(tr.probs[c])),
        ),
      ),
    );
    const right = pred === ex.label;
    const top = topTokens(a, 1)[0];
    // all of the target's scores equal (W_Q or W_K at zero): the softmax can only spread evenly
    const scores = tr.S[t];
    const flat = Math.max(...scores) - Math.min(...scores) < 1e-12;
    verdict.replaceChildren(
      "→ ",
      h("b", {}, d.classes[pred]),
      ` ${pct(tr.probs[pred])} `,
      h("span", { class: `verdict ${right ? "is-right" : "is-wrong"}` }, right ? "✓ right" : `✗ wrong (it is ${d.classes[ex.label]})`),
      flat
        ? `. Every score onto the target is ${fmt(scores[0])}, so the softmax gives each ${tokenNoun(d)} 1/${d.n}: the same weights as Act 1's uniform average.`
        : `. Most weight: ${tokenDesc(d, ex, top)}, ${pct(a[top])}.`,
    );
  }

  // ---- proof -----------------------------------------------------------------------
  const nextBtn = h("button", { type: "button" }, "Next example →");
  const lockLine = h("p", { class: "card-text lock-line" });
  const alphaLine = h("p", { class: "card-text" });
  const alphaRow = s("svg", { class: "alpha-row", viewBox: "0 0 300 44", role: "img" });
  const perDomain = h("p", { class: "card-note" });
  const shuffleBtn = h("button", { type: "button" }, "Shuffle tokens");
  const shuffleSvg = s("svg", { class: "shuffle", viewBox: "0 0 300 142", role: "img" });
  const shuffleText = h("p", { class: "card-text" });
  bodies[3].append(
    h("h3", {}, "Next example"),
    h("p", { class: "card-lede" }, "A new input from the same domain, through the same weights."),
    nextBtn,
    lockLine,
    alphaLine,
    alphaRow,
    perDomain,
    h("h3", {}, "Shuffle tokens"),
    h("p", { class: "card-lede" }, "The same tokens in a new order."),
    shuffleBtn,
    shuffleSvg,
    shuffleText,
    h(
      "p",
      { class: "takeaway" },
      "Only W_Q, W_K and W_V are learned and stored. The attention weights α are not: they are computed fresh from each input.",
    ),
  );
  nextBtn.addEventListener("click", () => {
    const st = store.get();
    store.set({ example: (st.example + 1) % dom(st).examples.length });
  });
  shuffleBtn.addEventListener("click", () => {
    shuffleSeed += 1;
    render();
  });

  function bars(svg: SVGSVGElement, a: Vector, labels: string[], y0: number, hgt: number, t: number, cls: string): number[] {
    const n = a.length;
    const [l, r] = [6, 294];
    const bw = (r - l) / n;
    const peak = Math.max(...a) || 1;
    const xs: number[] = [];
    a.forEach((v, i) => {
      const x = l + i * bw;
      const bh = Math.max(1, (v / peak) * hgt);
      xs.push(x + bw / 2);
      svg.append(
        s("rect", { x: x + 1, y: y0 + hgt - bh, width: bw - 2, height: bh, rx: 1.5, class: `abar ${cls}` }, s("title", {}, `token ${labels[i]}: ${pct(v)}`)),
        s("text", { x: x + bw / 2, y: y0 + hgt + 10, class: `tick${i === t ? " is-target" : ""}`, "text-anchor": "middle" }, labels[i]),
      );
    });
    return xs;
  }

  function renderProof(d: Domain, ex: Example, tr: AttentionTrace, st: State, cause: Cause, prev: State | null): void {
    const w = W(d);
    const nW = MATRICES.reduce((acc, m) => acc + w.W[m].length * w.W[m][0].length, 0);
    const fp = JSON.stringify(w.W);
    const movedExample = lastProof && lastProof.domain === d.id && lastProof.example !== st.example;
    const sameW = lastProof && lastProof.domain === d.id ? lastProof.W === fp : null;
    lockLine.replaceChildren(
      h("span", { class: "padlock", "aria-hidden": "true" }, "🔒︎"),
      " ",
      `W_Q, W_K, W_V: ${nW} numbers, ${describeProvenance(w.prov)}`,
      movedExample ? (sameW ? ", unchanged by the new example." : ", changed since the last example (you edited them).") : ".",
    );
    alphaLine.textContent = `α for example ${st.example + 1}: ${d.n} × ${d.n} = ${d.n * d.n} numbers, computed from this input. The target's row:`;
    alphaRow.replaceChildren();
    bars(alphaRow, tr.alpha[ex.target], Array.from({ length: d.n }, (_, i) => String(i + 1)), 2, 28, ex.target, "abar-alpha");
    if (cause === "click" && prev && prev.example !== st.example && prev.domain === st.domain) {
      alphaRow.classList.remove("pulse");
      void alphaRow.getBoundingClientRect();
      alphaRow.classList.add("pulse");
    }
    alphaRow.setAttribute("aria-label", `The target's attention weights for example ${st.example + 1}.`);
    perDomain.textContent =
      "Switching domain loads that domain's own weights: the formula is shared, the weights are not. Now: " +
      DOMAIN_IDS.map((id) => `${domains.get(id)!.title}, ${weights.has(id) ? describeProvenance(weights.get(id)!.prov) : "Pre-trained"}`).join("; ") +
      ".";
    lastProof = { domain: d.id, example: st.example, W: fp };

    // shuffle
    shuffleSvg.replaceChildren();
    if (!shuffleSeed) {
      shuffle = null;
      shuffleSvg.style.display = "none";
      shuffleText.textContent = "Press Shuffle tokens to reorder this example's tokens and run attention again.";
      return;
    }
    shuffleSvg.style.display = "";
    shuffle = shuffleProof(params(d, w), ex.X, ex.target, derangement(d.n, 1000 * d.n + shuffleSeed));
    const sp = shuffle;
    shuffleSvg.append(
      s("text", { x: 6, y: 9, class: "axis-label" }, "original order"),
      s("text", { x: 6, y: 140, class: "axis-label" }, "shuffled order: each bar labelled with its original position"),
    );
    const top = bars(shuffleSvg, sp.alpha, Array.from({ length: d.n }, (_, i) => String(i + 1)), 12, 34, ex.target, "abar-alpha");
    const bot = bars(shuffleSvg, sp.alphaShuffled, sp.perm.map((j) => String(j + 1)), 84, 34, sp.where, "abar-alpha");
    for (const j of topTokens(sp.alpha, 3)) {
      const k = sp.perm.indexOf(j);
      shuffleSvg.append(s("line", { x1: top[j], y1: 60, x2: bot[k], y2: 84 + 34 - 34 * (sp.alphaShuffled[k] / (Math.max(...sp.alphaShuffled) || 1)) - 2, class: "perm-link" }));
    }
    shuffleSvg.setAttribute("aria-label", "The target's weights before and after shuffling the tokens.");
    const pred = argmax(sp.probs);
    const pred2 = argmax(sp.probsShuffled);
    shuffleText.replaceChildren(
      `The target moved from position ${ex.target + 1} to ${sp.where + 1}. Each weight moved with its token: the largest mismatch is ${tiny(sp.alphaDiff)}, and z changes by ${tiny(sp.zDiff)}${sp.zDiff > 0 || sp.alphaDiff > 0 ? ", rounding only" : ""}. Prediction: ${d.classes[pred]} ${pct(sp.probs[pred])} before, ${d.classes[pred2]} ${pct(sp.probsShuffled[pred2])} after. `,
      h("b", {}, "Attention alone does not know the order"),
      " (it is permutation equivariant). Position encodings, taught next, add it.",
    );
  }

  // ---- rendering ---------------------------------------------------------------------
  function render(cause: Cause = "init", prev: State | null = null): void {
    const st = store.get();
    const d = dom(st);
    const ex = example(st);
    const sel = st.token ?? ex.target;
    const tr = attentionTrace(params(d, W(d)), ex.X, ex.target);
    renderParams(d);
    renderTransform(d, ex, tr, sel);
    renderProof(d, ex, tr, st, cause, prev);
    stream.setArcSource(3, () => tr.alpha[ex.target]);
  }

  store.subscribe((st, prev, cause) => {
    if (st.domain !== prev.domain || st.example !== prev.example) {
      shuffleSeed = 0;
      stepReport = null;
    }
    if (st.aim !== prev.aim) shuffleSeed = 0;
    if (st.domain !== prev.domain) {
      lastCell = null;
      selCell = { m: "W_Q", i: 0, j: 0 };
    }
    render(cause, prev);
  });
  render();
}
