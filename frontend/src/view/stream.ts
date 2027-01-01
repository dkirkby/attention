// The token stream, used across Acts: the domain's own token view (sky field,
// sound clip, or sentence) above the row of embedding bars X_1 … X_n. Clicking a
// token or its bar selects it; the arrow keys move the selection. There is one
// instance; each Act mounts it where its layout wants it.
//
// An Act may give the stream a row of weights onto the target (its α); the
// stream then draws them as arcs over the token view, from each token to the
// target, width and opacity growing with the weight, and the target's weight on
// itself as a ring. The numbers themselves are in the Act's own panel.

import { currentExample, possibleTargets } from "../model/target";
import type { Domain, Example } from "../model/types";
import type { Act, Cause, State, Store } from "../state";
import { h, s, fmt } from "./dom";
import { audioBackdrop, loadPcm, Player, wavePath, WAVE_H, WAVE_W, type AudioExtras } from "./tokens/audio";
import { tokensUrl } from "./shell";
import { drawField, imageBackdrop, objectLabels, patchCanvas, STRETCH_NOTE, TRUTH_LABEL, truthNote, type ImageExtras } from "./tokens/image";
import { tokenLabel, tokenName, tokenNoun, tokenNouns } from "./tokens/names";

const BARS_W = 640;
const BAR_HALF = 12; // half-width of a component bar at the domain's scale
const ROW = 7; // vertical pitch of one component
// The bars' scale is the 98th percentile of |X| over the domain's examples:
// the whitened image features have rare components near 12 that would flatten
// every other bar. Longer bars are clipped and capped; the tooltip has the value.
const SCALE_QUANTILE = 0.98;
const PAD = 6;
const ARC_MIN = 0.01; // weights below this draw no arc (they are still in the Act's numbers)

/** An arc's opacity, by the weight itself and not its share of the largest one, so
 *  equal small weights look faint beside one that decides. Solid from a half up. Over
 *  the sky field the faintest need more, or they vanish against it. */
export function arcOpacity(a: number, overImage = false): number {
  const faintest = overImage ? 0.5 : 0.2;
  return faintest + (1 - faintest) * Math.min(1, a / 0.5);
}

export type ArcSource = (st: State) => number[] | null;

/** Text only: who wrote this sentence, and what the models were trained and tested on. */
function sentenceNote(dom: Domain, ex: Example): string {
  const k = dom.examples.findIndex((e) => !e.payload?.written);
  return ex.payload?.written
    ? `Written for this page. The models were trained and tested on random sentences made from the same words, like Example ${k + 1}.`
    : "One of the random sentences: the models were trained and tested on thousands like it. Each holds several ambiguous words, and each of those has its own cue.";
}

export const AIM_LABEL = "Make this the target";

/** What else could be the target here, or why nothing else can. */
export function targetNote(dom: Domain, ex: Example, target: number): string {
  const rest = possibleTargets(ex).filter((o) => o.target !== target);
  if (rest.length) {
    const names = rest.map((o) => tokenName(dom, ex, o.target));
    const list = names.length > 1 ? `${names.slice(0, -1).join(", ")} or ${names.at(-1)}` : names[0];
    return `The target can also be ${list}. Select ${rest.length > 1 ? "one" : "it"} to switch.`;
  }
  switch (dom.id) {
    case "audio":
      return "No other frame can be the target: it must hold one echo and nothing else.";
    case "image":
      return "No other patch can be the target: each field has one faint source that could be a star or a galaxy.";
    case "text":
      return "No other word can be the target: this sentence has one ambiguous word.";
  }
}

export class Stream {
  readonly el: HTMLElement;
  private view = h("div", { class: "token-view" });
  private caption = h("p", { class: "stream-caption" });
  private controls = h("div", { class: "stream-controls" });
  private aims = h("p", { class: "stream-note" });
  private note = h("p", { class: "stream-note" });
  private origin = h("a", { target: "_blank", rel: "noopener" }, "How? Tokens Explorer ↗");
  private bars = s("svg", { class: "xbars", role: "img" });
  private buttons: HTMLButtonElement[] = [];
  private columns: SVGGElement[] = [];
  private canvas: HTMLCanvasElement | null = null;
  private player = new Player();
  private shown: { domain: string; example: number } | null = null;
  private maxAbs = new Map<string, number>();
  private arcs = s("svg", { class: "arcs", "aria-hidden": "true" });
  private arcSources = new Map<Act, ArcSource>();

  constructor(
    private store: Store,
    private domains: Map<string, Domain>,
  ) {
    this.el = h(
      "section",
      { class: "stream" },
      this.view,
      this.controls,
      this.note,
      h("p", { class: "stream-arrow" }, h("span", { "aria-hidden": "true" }, "↓ "), "each token becomes a vector · ", this.origin),
      h("div", { class: "xbars-wrap" }, this.bars),
      this.caption,
      this.aims,
    );
    store.subscribe((st, prev, cause) => this.update(st, prev, cause));
    this.update(store.get(), null, "init");
    // Arcs are drawn in the token view's own pixels, so redraw whenever it changes
    // size, including when the stream moves into a newly shown Act.
    new ResizeObserver(() => this.drawArcs()).observe(this.view);
  }

  /** The weights an Act wants drawn as arcs while it is showing. */
  setArcSource(act: Act, fn: ArcSource): void {
    this.arcSources.set(act, fn);
    this.drawArcs();
  }

  private dom(st: State): Domain {
    return this.domains.get(st.domain)!;
  }

  private update(st: State, prev: State | null, cause: Cause): void {
    const dom = this.dom(st);
    const ex = currentExample(dom, st);
    const rebuilt = !this.shown || this.shown.domain !== st.domain || this.shown.example !== st.example;
    if (rebuilt) {
      this.player.stop();
      this.build(dom, ex);
      this.shown = { domain: st.domain, example: st.example };
    }
    this.mark(dom, ex, st);
    this.drawArcs();
    if (cause === "click" && prev && prev.domain !== st.domain) this.collapse(dom);
  }

  private selected(st: State, ex: Example): number {
    return st.token ?? ex.target;
  }

  /** Select token j. The target is what is selected when nothing else is. */
  private select(j: number): void {
    const st = this.store.get();
    this.store.set({ token: j === currentExample(this.dom(st), st).target ? null : j });
  }

  // ---- building ----------------------------------------------------------

  private build(dom: Domain, ex: Example): void {
    this.view.replaceChildren();
    this.controls.replaceChildren();
    this.note.textContent = dom.kind === "text" ? sentenceNote(dom, ex) : ""; // the image's note follows its switch
    this.note.hidden = dom.kind === "audio";
    this.origin.href = tokensUrl(dom.id);
    this.buttons = [];
    this.canvas = null;
    const n = ex.X.length;
    let layer: HTMLElement;

    if (dom.kind === "image") {
      const { el, canvas } = imageBackdrop();
      const pay = ex.payload as unknown as ImageExtras;
      const labels = objectLabels(dom, ex);
      const truth = h("button", { type: "button" }, TRUTH_LABEL);
      // It gives away the answer, so every example starts with it off.
      let on = false;
      const show = () => {
        truth.setAttribute("aria-pressed", String(on));
        labels.hidden = !on;
        this.note.textContent = on ? truthNote(dom, ex) : STRETCH_NOTE;
        drawField(canvas, on ? pay.sharp : pay.pixels, ex.token_kind!);
      };
      truth.addEventListener("click", () => {
        on = !on;
        show();
      });
      show();
      this.controls.append(truth);
      this.canvas = canvas;
      layer = h("div", { class: "patch-grid", style: `--cols:${dom.shape[1]}` });
      el.append(layer, labels);
      this.view.append(el);
    } else if (dom.kind === "audio") {
      const { el, wave, playhead } = audioBackdrop();
      layer = h("div", { class: "note-row", style: `--cols:${n}` });
      el.append(layer);
      this.view.append(el);
      const pay = ex.payload as unknown as AudioExtras;
      const status = h("span", { class: "status" });
      const clip = h("button", { type: "button", class: "play" }, "▶ Play clip");
      const note = h("button", { type: "button", class: "play" }, "▶ Play selected frame");
      this.controls.append(clip, note, status);
      const pending = loadPcm(ex);
      pending
        .then((pcm) => wave.setAttribute("d", wavePath(pcm, WAVE_W, WAVE_H)))
        .catch((e: unknown) => (status.textContent = `Audio unavailable: ${String(e)}`));
      this.player.onProgress = (f) => {
        if (f === null) playhead.setAttribute("visibility", "hidden");
        else {
          const x = (f * WAVE_W).toFixed(1);
          playhead.setAttribute("x1", x);
          playhead.setAttribute("x2", x);
          playhead.setAttribute("visibility", "visible");
        }
      };
      clip.addEventListener("click", () => void pending.then((pcm) => this.player.play(pcm)));
      note.addEventListener("click", () => {
        const st = this.store.get();
        const j = this.selected(st, currentExample(dom, st));
        const k = pay.samples_per_token;
        void pending.then((pcm) => this.player.play(pcm, j * k, (j + 1) * k));
      });
    } else {
      layer = h("div", { class: "tokens tokens-text" });
      this.view.append(layer);
    }

    for (let j = 0; j < n; j++) {
      const b = h(
        "button",
        { type: "button", class: "token", tabindex: -1, "aria-label": tokenName(dom, ex, j) },
        h("span", { class: "token-label" }, tokenLabel(ex, j)),
      );
      if (ex.token_kind) b.title = ex.token_kind[j];
      b.addEventListener("click", () => this.select(j));
      layer.append(b);
      this.buttons.push(b);
    }
    layer.setAttribute("role", "group");
    layer.setAttribute("aria-label", `${n} ${tokenNouns(dom)}; arrow keys move the selection`);
    layer.addEventListener("keydown", (e) => this.key(e, dom));
    this.arcs.setAttribute("class", `arcs arcs-${dom.kind}`);
    this.view.append(this.arcs);

    this.buildBars(dom, ex);
  }

  private key(e: KeyboardEvent, dom: Domain): void {
    const st = this.store.get();
    const ex = currentExample(dom, st);
    const n = ex.X.length;
    const cols = dom.layout === "grid" ? dom.shape[1] : n;
    const j = this.selected(st, ex);
    const step: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols };
    let k: number | null = null;
    if (e.key in step) {
      k = j + step[e.key];
      if (dom.layout === "seq" && (e.key === "ArrowUp" || e.key === "ArrowDown")) k = null;
    } else if (e.key === "Home") k = 0;
    else if (e.key === "End") k = n - 1;
    if (k === null || k < 0 || k >= n) return;
    e.preventDefault();
    this.select(k);
    this.buttons[k].focus();
  }

  private scale(dom: Domain): number {
    let m = this.maxAbs.get(dom.id);
    if (m === undefined) {
      const v = dom.examples.flatMap((e) => e.X.flat().map(Math.abs)).sort((a, b) => a - b);
      m = v[Math.floor(SCALE_QUANTILE * (v.length - 1))];
      this.maxAbs.set(dom.id, m);
    }
    return m;
  }

  private buildBars(dom: Domain, ex: Example): void {
    const n = ex.X.length;
    const d = dom.d;
    const pitch = BARS_W / n;
    const colH = d * ROW + 2 * PAD;
    const H = colH + 23; // room for the label and its subscript
    const m = this.scale(dom);
    this.bars.replaceChildren();
    this.bars.setAttribute("viewBox", `0 0 ${BARS_W} ${H}`);
    this.bars.setAttribute("aria-label", `The embeddings X1 to X${n}: ${d} numbers per ${tokenNoun(dom)}, drawn as bars left (negative) or right (positive) of each column's axis, to ±${fmt(m)}; longer bars are clipped and capped.`);
    this.columns = [];
    for (let j = 0; j < n; j++) {
      const cx = pitch * (j + 0.5);
      const g = s("g", { class: "xcol" });
      g.append(s("title", {}, `X${j + 1} (${tokenName(dom, ex, j)}) = [${ex.X[j].map((v) => fmt(v)).join(", ")}]`));
      g.append(s("rect", { class: "xcol-box", x: cx - BAR_HALF - 4, y: 0.5, width: 2 * BAR_HALF + 8, height: colH, rx: 6 }));
      g.append(s("line", { class: "xcol-axis", x1: cx, x2: cx, y1: PAD - 2, y2: colH - PAD + 2 }));
      for (let i = 0; i < d; i++) {
        const v = ex.X[j][i];
        const clipped = Math.abs(v) > m;
        const w = (Math.min(Math.abs(v), m) / m) * BAR_HALF;
        const y = PAD + i * ROW + 1;
        g.append(s("rect", { class: "xbar", x: v < 0 ? cx - w : cx, y, width: Math.max(w, 0.5), height: ROW - 2, rx: 1 }));
        if (clipped) {
          const xe = v < 0 ? cx - w : cx + w;
          g.append(s("line", { class: "xbar-cap", x1: xe, x2: xe, y1: y - 1, y2: y + ROW - 1 }));
        }
      }
      const label = s("text", { class: "xcol-label", x: cx, y: colH + 14, "text-anchor": "middle" }, "X");
      label.append(s("tspan", { "baseline-shift": "sub", "font-size": "75%" }, String(j + 1)));
      g.append(label);
      g.addEventListener("click", () => this.select(j));
      this.bars.append(g);
      this.columns.push(g);
    }
  }

  // ---- marking ----------------------------------------------------------

  private mark(dom: Domain, ex: Example, st: State): void {
    const sel = this.selected(st, ex);
    this.buttons.forEach((b, j) => {
      b.classList.toggle("is-selected", j === sel);
      b.classList.toggle("is-target", j === ex.target);
      b.setAttribute("aria-pressed", String(j === sel));
      b.tabIndex = j === sel ? 0 : -1;
    });
    this.columns.forEach((g, j) => {
      g.classList.toggle("is-selected", j === sel);
      g.classList.toggle("is-target", j === ex.target);
    });
    const t = tokenName(dom, ex, ex.target);
    this.caption.replaceChildren(
      h("span", { class: "tag tag-target" }, "target"),
      ` ${t}`,
      sel === ex.target ? " · selected" : h("span", {}, " · ", h("span", { class: "tag tag-selected" }, "selected"), ` ${tokenName(dom, ex, sel)}`),
    );
    const own = dom.examples[st.example];
    if (sel !== ex.target && possibleTargets(own).some((o) => o.target === sel)) {
      const make = h("button", { type: "button" }, AIM_LABEL);
      make.addEventListener("click", () => {
        this.store.set({ aim: sel === own.target ? null : sel });
        this.buttons[sel].focus({ preventScroll: true }); // this button is gone: the token keeps the keyboard's place
      });
      this.caption.append(" ", make);
    }
    this.aims.textContent = targetNote(dom, own, ex.target);
  }

  // ---- arcs -----------------------------------------------------------------

  private drawArcs(): void {
    const st = this.store.get();
    const source = this.arcSources.get(st.act);
    const alpha = source?.(st) ?? null;
    this.arcs.replaceChildren();
    // The arcs' space stays when an Act has none to draw for now (Act 2 without the
    // softmax): otherwise the page below jumps, and the toggle with it.
    this.view.classList.toggle("has-arcs", source !== undefined);
    if (!alpha || !this.buttons.length) return;
    const box = this.view.getBoundingClientRect();
    if (!box.width) return; // hidden: the ResizeObserver redraws once shown
    const dom = this.dom(st);
    const ex = currentExample(dom, st);
    const seq = dom.layout === "seq";
    this.arcs.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    // seq: arcs leave from the top of each token and bow upward; grid: centre to centre
    const at = this.buttons.map((b) => {
      const r = b.getBoundingClientRect();
      return { x: r.left - box.left + r.width / 2, y: seq ? r.top - box.top : r.top - box.top + r.height / 2 };
    });
    const t = ex.target;
    const order = alpha.map((_, j) => j).sort((i, j) => alpha[i] - alpha[j]);
    for (const j of order) {
      const a = alpha[j];
      if (a < ARC_MIN) continue;
      const opacity = arcOpacity(a, !seq).toFixed(3);
      const style = `stroke-width:${(1 + 8 * a).toFixed(2)};opacity:${opacity}`;
      if (j === t) {
        this.arcs.append(s("circle", { class: "arc arc-self", cx: at[t].x, cy: at[t].y, r: seq ? 9 : 12, style }));
        continue;
      }
      const p = at[j];
      const q = at[t];
      const dx = q.x - p.x;
      const dy = q.y - p.y;
      const dist = Math.hypot(dx, dy);
      let cx: number;
      let cy: number;
      if (seq) {
        cx = (p.x + q.x) / 2;
        cy = Math.min(p.y, q.y) - Math.min(70, 14 + 0.22 * dist);
      } else {
        const bow = 0.22 * dist; // perpendicular, always to the left of the direction of travel
        cx = (p.x + q.x) / 2 - (dy / dist) * bow;
        cy = (p.y + q.y) / 2 + (dx / dist) * bow;
      }
      this.arcs.append(s("path", { class: "arc", d: `M${p.x.toFixed(1)} ${p.y.toFixed(1)}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${q.x.toFixed(1)} ${q.y.toFixed(1)}`, style }));
      this.arcs.append(s("circle", { class: "arc-dot", cx: p.x, cy: p.y, r: (2.5 + 3 * a).toFixed(2), style: `opacity:${opacity}` }));
    }
  }

  // ---- the collapse animation ---------------------------------------------

  /** The raw tokens fly into their embedding columns. Click-triggered only. */
  private collapse(dom: Domain): void {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (typeof Element.prototype.animate !== "function") return;
    const grid = dom.layout === "grid" ? dom.shape[1] : 0;
    const DUR = 520;
    const STAGGER = 22;
    this.buttons.forEach((b, j) => {
      const from = b.getBoundingClientRect();
      const to = this.columns[j].getBoundingClientRect();
      if (!from.width || !to.width) return;
      const ghost = h("div", { class: "ghost", "aria-hidden": "true" });
      if (this.canvas && grid) ghost.append(patchCanvas(this.canvas, j, grid, Math.round(from.width)));
      else ghost.textContent = b.textContent;
      Object.assign(ghost.style, { left: `${from.left}px`, top: `${from.top}px`, width: `${from.width}px`, height: `${from.height}px` });
      document.body.append(ghost);
      const dx = to.left + to.width / 2 - (from.left + from.width / 2);
      const dy = to.top + to.height / 2 - (from.top + from.height / 2);
      const sx = to.width / from.width;
      const sy = to.height / from.height;
      const delay = j * STAGGER;
      ghost
        .animate(
          [
            { transform: "none", opacity: 0.95 },
            { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, opacity: 0.15 },
          ],
          { duration: DUR, delay, easing: "cubic-bezier(.5,0,.3,1)", fill: "backwards" },
        )
        .finished.finally(() => ghost.remove());
      this.columns[j].animate([{ opacity: 0 }, { opacity: 1 }], { duration: 200, delay: delay + DUR * 0.7, fill: "backwards" });
    });
  }
}
