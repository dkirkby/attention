// The token stream, used across Acts: the domain's own token view (sky field,
// melody, or sentence) above the row of embedding bars X_1 … X_n. Clicking a
// token or its bar selects it; the arrow keys move the selection. There is one
// instance; each Act mounts it where its layout wants it.

import type { Domain, Example } from "../model/types";
import type { Cause, State, Store } from "../state";
import { h, s, fmt } from "./dom";
import { audioBackdrop, loadPcm, Player, wavePath, WAVE_H, WAVE_W, type AudioExtras } from "./tokens/audio";
import { drawField, imageBackdrop, patchCanvas } from "./tokens/image";
import { tokenLabel, tokenName, tokenNoun } from "./tokens/names";

const BARS_W = 640;
const BAR_HALF = 12; // half-width of a component bar at the domain's scale
const ROW = 7; // vertical pitch of one component
// The bars' scale is the 98th percentile of |X| over the domain's examples:
// the whitened image features have rare components near 12 that would flatten
// every other bar. Longer bars are clipped and capped; the tooltip has the value.
const SCALE_QUANTILE = 0.98;
const PAD = 6;

export class Stream {
  readonly el: HTMLElement;
  private view = h("div", { class: "token-view" });
  private caption = h("p", { class: "stream-caption" });
  private controls = h("div", { class: "stream-controls" });
  private bars = s("svg", { class: "xbars", role: "img" });
  private buttons: HTMLButtonElement[] = [];
  private columns: SVGGElement[] = [];
  private canvas: HTMLCanvasElement | null = null;
  private player = new Player();
  private shown: { domain: string; example: number } | null = null;
  private maxAbs = new Map<string, number>();

  constructor(
    private store: Store,
    private domains: Map<string, Domain>,
  ) {
    this.el = h(
      "section",
      { class: "stream" },
      this.view,
      this.controls,
      h("p", { class: "stream-arrow", "aria-hidden": "true" }, "↓ each token becomes a vector"),
      h("div", { class: "xbars-wrap" }, this.bars),
      this.caption,
    );
    store.subscribe((st, prev, cause) => this.update(st, prev, cause));
    this.update(store.get(), null, "init");
  }

  private dom(st: State): Domain {
    return this.domains.get(st.domain)!;
  }

  private update(st: State, prev: State | null, cause: Cause): void {
    const dom = this.dom(st);
    const ex = dom.examples[st.example];
    const rebuilt = !this.shown || this.shown.domain !== st.domain || this.shown.example !== st.example;
    if (rebuilt) {
      this.player.stop();
      this.build(dom, ex);
      this.shown = { domain: st.domain, example: st.example };
    }
    this.mark(dom, ex, st);
    if (cause === "click" && prev && prev.domain !== st.domain) this.collapse(dom);
  }

  private selected(st: State, ex: Example): number {
    return st.token ?? ex.target;
  }

  // ---- building ----------------------------------------------------------

  private build(dom: Domain, ex: Example): void {
    this.view.replaceChildren();
    this.controls.replaceChildren();
    this.buttons = [];
    this.canvas = null;
    const n = ex.X.length;
    let layer: HTMLElement;

    if (dom.kind === "image") {
      const { el, canvas } = imageBackdrop();
      drawField(canvas, ex);
      this.canvas = canvas;
      layer = h("div", { class: "patch-grid", style: `--cols:${dom.shape[1]}` });
      el.append(layer);
      this.view.append(el);
    } else if (dom.kind === "audio") {
      const { el, wave, playhead } = audioBackdrop();
      layer = h("div", { class: "note-row", style: `--cols:${n}` });
      el.append(layer);
      this.view.append(el);
      const pay = ex.payload as unknown as AudioExtras;
      const status = h("span", { class: "status" });
      const clip = h("button", { type: "button", class: "play" }, "▶ Play melody");
      const note = h("button", { type: "button", class: "play" }, "▶ Play selected note");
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
        const j = this.selected(this.store.get(), ex);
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
      b.addEventListener("click", () => this.store.set({ token: j === ex.target ? null : j }));
      layer.append(b);
      this.buttons.push(b);
    }
    layer.setAttribute("role", "group");
    layer.setAttribute("aria-label", `${n} ${tokenNoun(dom)}s; arrow keys move the selection`);
    layer.addEventListener("keydown", (e) => this.key(e, dom, ex));

    this.buildBars(dom, ex);
  }

  private key(e: KeyboardEvent, dom: Domain, ex: Example): void {
    const n = ex.X.length;
    const cols = dom.layout === "grid" ? dom.shape[1] : n;
    const j = this.selected(this.store.get(), ex);
    const step: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols };
    let k: number | null = null;
    if (e.key in step) {
      k = j + step[e.key];
      if (dom.layout === "seq" && (e.key === "ArrowUp" || e.key === "ArrowDown")) k = null;
    } else if (e.key === "Home") k = 0;
    else if (e.key === "End") k = n - 1;
    if (k === null || k < 0 || k >= n) return;
    e.preventDefault();
    this.store.set({ token: k === ex.target ? null : k });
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
    const H = colH + 18;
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
      g.addEventListener("click", () => this.store.set({ token: j === ex.target ? null : j }));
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
