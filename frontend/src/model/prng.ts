// Seeded randomness for the scaling stress test, so every run and every
// screenshot shows the same draws. mulberry32 + Box-Muller.

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function normals(seed: number, count: number): number[] {
  const u = mulberry32(seed);
  const out: number[] = [];
  while (out.length < count) {
    const u1 = Math.max(u(), Number.MIN_VALUE);
    const u2 = u();
    const r = Math.sqrt(-2 * Math.log(u1));
    out.push(r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2));
  }
  return out.slice(0, count);
}
