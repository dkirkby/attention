// The sky image: the 32×32 field drawn on a canvas, with the 4×4 patches as
// buttons over it. The display uses the same asinh stretch the features do,
// so what the class sees is what the model's tokens were computed from.

import type { Example } from "../../model/types";
import { h } from "../dom";

export const IMAGE_PX = 288; // on-screen size of the field

export interface ImageExtras {
  pixels: number[][];
  stretch: number;
  patch: number;
}

/** Gray levels 0..255 for the field: asinh stretch, black at −2σ of the noise. */
export function grayLevels(px: number[][], stretch: number): Uint8ClampedArray {
  const vals = px.flat().map((p) => Math.asinh(p / stretch));
  const lo = Math.asinh(-2 / stretch);
  const hi = Math.max(...vals);
  return Uint8ClampedArray.from(vals, (v) => (255 * (v - lo)) / (hi - lo));
}

export function drawField(canvas: HTMLCanvasElement, ex: Example): void {
  const pay = ex.payload as unknown as ImageExtras;
  const rows = pay.pixels.length;
  const cols = pay.pixels[0].length;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(cols, rows);
  const g = grayLevels(pay.pixels, pay.stretch);
  for (let i = 0; i < g.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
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
