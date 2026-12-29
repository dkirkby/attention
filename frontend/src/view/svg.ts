// Small SVG helpers shared by the plane views of Acts 2 and 3.

import { s } from "./dom";

/**
 * Places labels just beyond points, outward from a centre; when that spot is
 * taken (points close together or vectors pointing the same way), a label
 * steps sideways, then farther out.
 */
export function labelPlacer(cx: number, cy: number): (x: number, y: number, gap?: number) => { x: number; y: number } {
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
export function svgSub(base: string, index: string | number, attrs: Record<string, string | number>): SVGTextElement {
  return s("text", attrs, base, s("tspan", { "baseline-shift": "sub", "font-size": "0.72em" }, String(index)));
}
