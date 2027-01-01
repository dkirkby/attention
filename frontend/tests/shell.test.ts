// The DOM-free parts of the shell: the state rules, the URL hash, the WAV
// reader and the sky field's display stretch.

import { describe, expect, it } from "vitest";
import { envelope, parseWav } from "../src/model/wav";
import { MODES, type Domain } from "../src/model/types";
import { DEFAULT_STATE, formatHash, parseHash, reduce, Store, type Bounds, type State } from "../src/state";
import { arcOpacity } from "../src/view/stream";
import { grayLevels, whiteLevel, type ImageExtras } from "../src/view/tokens/image";
import type { AudioExtras } from "../src/view/tokens/audio";
import { domains, readBytes } from "./load";

const byId = Object.fromEntries(domains.map((d) => [d.id, d]));
const aims = (d: Domain) => d.examples.map((ex) => ex.others.map((o) => o.target));
const bounds: Bounds = {
  examples: { audio: byId.audio.examples.length, image: byId.image.examples.length, text: byId.text.examples.length },
  tokens: { audio: byId.audio.n, image: byId.image.n, text: byId.text.n },
  aims: { audio: aims(byId.audio), image: aims(byId.image), text: aims(byId.text) },
};

describe("URL hash", () => {
  it("round-trips every state the shell can reach", () => {
    for (const domain of ["audio", "image", "text"] as const) {
      for (const act of [1, 2, 3] as const) {
        for (let example = 0; example < bounds.examples[domain]; example++) {
          for (const aim of [null, ...bounds.aims[domain][example]]) {
            for (const token of [null, 0, bounds.tokens[domain] - 1]) {
              for (const mode of MODES) {
                const s: State = { act, domain, example, aim, token, mode };
                expect(parseHash(formatHash(s), bounds)).toEqual(s);
              }
            }
          }
        }
      }
    }
  });

  it("numbers examples and tokens from 1, as on screen", () => {
    expect(formatHash({ act: 2, domain: "audio", example: 3, aim: null, token: 6, mode: "alone" })).toBe("#act2/audio/e4/t7");
    expect(parseHash("#act2/audio/e4/t7", bounds)).toEqual({ act: 2, domain: "audio", example: 3, aim: null, token: 6, mode: "alone" });
  });

  it("names a chosen target, and ignores one the example does not allow", () => {
    expect(formatHash({ ...DEFAULT_STATE, domain: "text", example: 1, aim: 8 })).toBe("#act1/text/e2/target9");
    expect(parseHash("#act1/text/target9/e2", bounds).aim).toBe(8); // in any order
    expect(parseHash("#act1/text/e2/target2", bounds).aim).toBeNull(); // "gymnast" has one sense
    expect(parseHash("#act1/text/e2/target12", bounds).aim).toBeNull(); // its own target
    expect(parseHash("#act1/image/e1/target5", bounds).aim).toBeNull();
  });

  it("reads the parts after the domain by their form, so any may be left out", () => {
    expect(parseHash("#act1/text/attention", bounds)).toEqual({ ...DEFAULT_STATE, domain: "text", mode: "attention" });
    expect(parseHash("#act1/text/t5/e2", bounds)).toEqual({ ...DEFAULT_STATE, domain: "text", example: 1, token: 4 });
    expect(formatHash({ ...DEFAULT_STATE, mode: "local" })).toBe("#act1/audio/e1/local");
    expect(parseHash("#act1/audio/e1/softmax", bounds)).toEqual(DEFAULT_STATE);
  });

  it("falls back part by part on anything unreadable", () => {
    expect(parseHash("", bounds)).toEqual(DEFAULT_STATE);
    expect(parseHash("#act9/image/e3", bounds)).toEqual({ ...DEFAULT_STATE, domain: "image", example: 2 });
    expect(parseHash("#act1/audio/e0", bounds).example).toBe(0); // e0 is not a screen number: falls back
    expect(parseHash("#act3/video/e2/t3", bounds)).toEqual({ ...DEFAULT_STATE, act: 3 });
    expect(parseHash("#act1/text/e99/t3", bounds)).toEqual({ ...DEFAULT_STATE, domain: "text", token: 2 });
    expect(parseHash("#act1/text/e2/t13", bounds)).toEqual({ ...DEFAULT_STATE, domain: "text", example: 1 }); // text has 12 words
    expect(parseHash("#act1/text/e2/t0", bounds).token).toBeNull();
  });
});

describe("state rules", () => {
  const s: State = { act: 2, domain: "audio", example: 3, aim: 8, token: 5, mode: "local" };

  it("a new domain starts at its first example, on the target", () => {
    expect(reduce(s, { domain: "image" })).toEqual({ act: 2, domain: "image", example: 0, aim: null, token: null, mode: "local" });
  });

  it("a new example starts on its target; the act is kept", () => {
    expect(reduce(s, { example: 4 })).toEqual({ act: 2, domain: "audio", example: 4, aim: null, token: null, mode: "local" });
  });

  it("a newly chosen target is selected; selecting a token keeps the target", () => {
    expect(reduce(s, { aim: null })).toEqual({ ...s, aim: null, token: null });
    expect(reduce(s, { token: 2 })).toEqual({ ...s, token: 2 });
  });

  it("switching act keeps domain, example, target and token", () => {
    expect(reduce(s, { act: 3 })).toEqual({ ...s, act: 3 });
  });

  it("a full state (from a hash) is taken as given", () => {
    const t: State = { act: 1, domain: "text", example: 1, aim: 8, token: 4, mode: "uniform" };
    expect(reduce(s, t)).toEqual(t);
  });

  it("the store notifies only on a change, with its cause", () => {
    const store = new Store(s);
    const seen: string[] = [];
    store.subscribe((n, p, cause) => seen.push(`${p.act}->${n.act}:${cause}`));
    store.set({ act: 2 });
    store.set({ act: 1 }, "hash");
    expect(seen).toEqual(["2->1:hash"]);
  });
});

describe("audio payload", () => {
  const pcmOf = (ex: (typeof byId.audio.examples)[number]) => {
    const bytes = readBytes(`public/data/${(ex.payload as unknown as AudioExtras).wav}`);
    return parseWav(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
  };
  const peak = (x: Float32Array) => Math.max(...Array.from(x, Math.abs));

  it("one gain for every clip, so loudness compares: the loudest peaks at 0.9", () => {
    const peaks = byId.audio.examples.map((ex) => peak(pcmOf(ex).samples));
    expect(Math.max(...peaks)).toBeCloseTo(0.9, 3);
  });

  for (const ex of byId.audio.examples) {
    it(`${ex.id}: the WAV holds one slot of samples per note`, () => {
      const pay = ex.payload as unknown as AudioExtras;
      const pcm = pcmOf(ex);
      expect(pcm.sampleRate).toBe(pay.sample_rate);
      expect(pcm.samples.length).toBe(pay.samples_per_token * byId.audio.n);
      expect(peak(pcm.samples)).toBeLessThanOrEqual(0.9 + 1e-4);
      const { lo, hi } = envelope(pcm.samples, 640);
      expect(Math.max(...hi)).toBeCloseTo(Math.max(...pcm.samples), 6);
      expect(Math.min(...lo)).toBeCloseTo(Math.min(...pcm.samples), 6);
    });
  }

  it("rejects a file that is not 16-bit mono PCM", () => {
    expect(() => parseWav(new ArrayBuffer(44))).toThrow(/not a WAV/);
  });
});

describe("sky field display", () => {
  it("uses the full gray range and keeps the pixel order", () => {
    for (const ex of byId.image.examples) {
      const pay = ex.payload as unknown as ImageExtras;
      const g = grayLevels(pay.pixels, whiteLevel(pay.pixels, ex.token_kind!));
      expect(g.length).toBe(pay.pixels.length * pay.pixels[0].length);
      expect(Math.max(...g)).toBe(255);
      // monotone: a brighter pixel is never drawn darker
      const flat = pay.pixels.flat();
      const order = flat.map((_, i) => i).sort((a, b) => flat[a] - flat[b]);
      for (let i = 1; i < order.length; i++) expect(g[order[i]]).toBeGreaterThanOrEqual(g[order[i - 1]]);
    }
  });

  it("does not let a cosmic ray set the white level", () => {
    for (const ex of byId.image.examples) {
      const pay = ex.payload as unknown as ImageExtras;
      const kinds = ex.token_kind!;
      const brightest = Math.max(...pay.pixels.flatMap((row, y) => row.filter((_, x) => kinds[4 * Math.floor(y / 8) + Math.floor(x / 8)] !== "cosmic ray")));
      expect(whiteLevel(pay.pixels, kinds)).toBe(brightest);
    }
  });
});

describe("arcs", () => {
  it("fade with the weight itself, so a uniform average looks fainter than attention", () => {
    expect(arcOpacity(1 / 16)).toBeLessThan(0.35);
    expect(arcOpacity(0.44)).toBeGreaterThan(0.85);
    expect(arcOpacity(1)).toBe(1);
    expect(arcOpacity(1 / 16, true)).toBeLessThan(0.6);
    expect(arcOpacity(1, true)).toBe(1);
  });
});
