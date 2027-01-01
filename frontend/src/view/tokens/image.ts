// The sky image: the 32×32 field drawn on a canvas, with the 4×4 patches as
// buttons over it. The display uses an asinh stretch, as the features do, but
// a stronger one, so that galaxies show beside the much brighter stars.

import type { Domain, Example } from "../../model/types";
import { h } from "../dom";

export const IMAGE_PX = 288; // on-screen size of the field

export interface ImageExtras {
  pixels: number[][];
  /** The same objects with no noise and almost no blur. The models never see it. */
  sharp: number[][];
  seeing: number; // the blur's sigma in this field, in pixels
  stretch: number; // the features' own stretch, not the display's
  patch: number;
}

/** The display's asinh stretch; the features' is 10, which leaves most galaxies nearly black. */
const DISPLAY_STRETCH = 3;

export const STRETCH_NOTE = "Brightness is stretched so that faint galaxies show beside bright stars. The model's tokens use a gentler stretch.";

/** The brightest pixel of any patch but the cosmic rays', which would otherwise set white
 *  for the whole field and leave everything else dark. */
export function whiteLevel(px: number[][], kinds: string[]): number {
  const side = Math.sqrt(kinds.length);
  const p = px.length / side;
  let top = 0;
  px.forEach((row, y) =>
    row.forEach((v, x) => {
      if (kinds[Math.floor(y / p) * side + Math.floor(x / p)] !== "cosmic ray") top = Math.max(top, v);
    }),
  );
  return top;
}

/** Gray levels 0..255 for the field: asinh stretch, black at −2σ of the noise, white at `white`. */
export function grayLevels(px: number[][], white: number): Uint8ClampedArray {
  const vals = px.flat().map((p) => Math.asinh(p / DISPLAY_STRETCH));
  const lo = Math.asinh(-2 / DISPLAY_STRETCH);
  const hi = Math.asinh(white / DISPLAY_STRETCH);
  return Uint8ClampedArray.from(vals, (v) => (255 * (v - lo)) / (hi - lo));
}

export function drawField(canvas: HTMLCanvasElement, pixels: number[][], kinds: string[]): void {
  const rows = pixels.length;
  const cols = pixels[0].length;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(cols, rows);
  const g = grayLevels(pixels, whiteLevel(pixels, kinds));
  for (let i = 0; i < g.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/** The switch that shows what the generator put in the field, the answer included. */
export const TRUTH_LABEL = "Perfect seeing, with labels";

/** What each patch really holds: the target by its class, null where there is nothing. */
export function objects(dom: Domain, ex: Example): (string | null)[] {
  return ex.token_kind!.map((k, j) => (j === ex.target ? dom.classes[ex.label] : k === "empty" ? null : k));
}

/** Whether patch j's light sits in its lower half, where its name would hide it.
 *  Stars and galaxies are centred, so in practice this moves cosmic rays' names. */
export function lowInPatch(pay: ImageExtras, j: number): boolean {
  const p = pay.patch;
  const side = pay.sharp.length / p;
  const [row, col] = [Math.floor(j / side), j % side];
  const light = (from: number, to: number) =>
    pay.sharp.slice(row * p + from, row * p + to).reduce((t, r) => t + r.slice(col * p, (col + 1) * p).reduce((a, b) => a + b, 0), 0);
  return light(p / 2, p) > 1.05 * light(0, p / 2);
}

export function objectLabels(dom: Domain, ex: Example): HTMLElement {
  const pay = ex.payload as unknown as ImageExtras;
  return h(
    "div",
    { class: "object-grid", style: `--cols:${dom.shape[1]}`, "aria-hidden": "true" },
    ...objects(dom, ex).map((o, j) => h("div", { class: lowInPatch(pay, j) ? "is-low" : "" }, o === null ? null : h("span", { class: "object-tag" }, o))),
  );
}

/** The sharp view in words: the answer, and why the real image hides it. */
export function truthNote(dom: Domain, ex: Example): string {
  const pay = ex.payload as unknown as ImageExtras;
  const what = dom.classes[ex.label];
  const shape = what === "star" ? "a point of light" : "wider than a point";
  const cosmic = ex.token_kind!.includes("cosmic ray") ? " Cosmic rays hit the camera itself, so they are never blurred." : "";
  return (
    `The same objects with no noise and almost no blur. The target is a ${what}: ${shape}. ` +
    `In the real image the air blurs every star to the same width, here ${pay.seeing.toFixed(2)} pixels (sigma), and a bright star shows it.${cosmic} ` +
    "The model never sees this view."
  );
}

export function imageBackdrop(): { el: HTMLElement; canvas: HTMLCanvasElement } {
  const canvas = h("canvas", { class: "field", "aria-hidden": "true" });
  const el = h("div", { class: "tokens tokens-image", style: `--field:${IMAGE_PX}px` }, canvas);
  return { el, canvas };
}

/** A copy of one patch, for the collapse animation's ghost. */
export function patchCanvas(source: HTMLCanvasElement, j: number, grid: number, size: number): HTMLCanvasElement {
  const c = document.createElement("canvas");
  const p = source.width / grid;
  c.width = c.height = size;
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(source, (j % grid) * p, Math.floor(j / grid) * p, p, p, 0, 0, size, size);
  return c;
}
