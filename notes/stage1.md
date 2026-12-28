# Stage 1 — pipeline, snapshot, and the browser's math

27 December 2026. `uv run attention train` (≈40 s on 10 cores), `publish`, `verify`;
`cd frontend && npm test`.

## What exists

- **Training** (`src/attention/train.py`): for music, astro and text, each of the four
  context modes once (seed 0) on the domain's fixed X, plus a seeded random
  W_Q, W_K, W_V (seed 12345) for Act 3. Test accuracies of the shipped models:

  | domain | alone | uniform | local | attention |
  |---|---|---|---|---|
  | audio (music) | 49.7 | 70.2 | 59.2 | 100.0 |
  | image (astro) | 63.7 | 73.4 | 65.8 | 93.8 |
  | text | 50.5 | 75.6 | 64.2 | 100.0 |

  These are Stage 0's seed-0 runs, retrained by the shared loop (`gate.py` now uses it
  too, and reproduces `notes/stage0.json` exactly).
- **Snapshot** (`frontend/public/data/`, 1.98 MB): `audio.json`, `image.json`,
  `text.json`, eight 16-bit 8 kHz WAV clips, `manifest.json` with SHA-256 per file.
- **Golden fixtures** (`frontend/tests/fixtures/<id>.golden.json`, not deployed): every
  display example's full trace in every mode, the three break toggles, and the
  gradient plus post-step losses from the pre-trained and from the random W.
- **Browser math** (`frontend/src/model/`): `attention.ts` (forward, modes, breaks,
  batch loss), `gradient.ts` (analytic gradient, step), `stress.ts` + `prng.ts`
  (scaling stress test), `snapshot.ts` (validate + load through `BASE_URL`),
  `types.ts` (the schema mirror), `linalg.ts`.
- A placeholder `index.html` + `src/main.ts` that loads and validates the snapshot, so
  `npm run build` works before Stage 2's shell.

## Verified

- `verify`: every golden value re-derived from the snapshot alone; attention's output
  agrees with `torch.nn.functional.scaled_dot_product_attention`; hashes; α rows sum
  to 1; every learning-rate stop lowers the loss from random W, and the smallest lowers
  it from pre-trained W too; pre-trained beats random on the step batch.
- **A clean retrain reproduces the snapshot byte for byte** (identical manifest).
- vitest, 52 tests: the browser matches PyTorch to 1e-9 on every trace and break and
  1e-8 on gradients and post-step losses; the analytic gradient matches centred finite
  differences (independent of PyTorch); Shuffle permutes α and Z exactly and leaves the
  prediction unchanged; no non-finite value in any domain × example × mode × break,
  for pre-trained and random W; traces never mutate the snapshot; the snapshot passes
  the app's own validation and its hashes.
- pytest, 22 tests. `npm run typecheck` and `npm run build` are clean; the built site
  serves the snapshot under `/attention/` (a leading-slash path 404s, as it must).

## Decisions and corrections made here

1. **Rounding before goldens.** Parameters and X are rounded to 7 significant digits,
   then the goldens are computed in float64 from the rounded values, so the float64
   browser can be held to 1e-9 rather than to float32 noise.
2. **Display examples are not hand-picked**: the first 4 of each class from a separate
   64-example display split. Attention gets 8/8, 7/8 and 8/8 of them right (audio,
   image, text); the other modes 3–6 of 8. Each example records `evidence`, the tokens
   that decide it (music: the key-defining note; image: the stars; text: the target's
   own cue), for display after the fact.
3. **Learning-rate stops: 0.03, 0.1, 0.3, not 0.1, 1, 10.** The first choice was wrong:
   from pre-trained W, audio and text sit at loss ≈ 0 (a step changes nothing visible),
   and on the image lr 1 and 10 *raise* the loss (0.17 → 1.76, 11.66). Stepping from
   random W is where Step means something; there, one step at each of 0.03, 0.1, 0.3
   lowers the loss in every domain (e.g. text 4.93 → 4.47, 3.83, 3.78). On text, 0.3
   diverges after a few repeated steps (30 steps: 13.6), a fair lesson about step size.
   From random W with the readout fixed, 30 steps at the best stop reach 75–86%
   accuracy on the step batch, not the pre-trained level.
4. **The scaling stress test summarises 64 draws.** PLAN.md §9 promised "max weight
   > 0.99" at d_k = 512 without scaling; over 500 draws the median is 1.000 and the mean
   entropy 0.17 bits, but 29% of single draws stay below 0.99 (the two largest scores
   happen to be close), and the first seeded draw gave 0.68. With scaling, mean entropy
   is ≈ 3.0 bits at every d_k (uniform over 12 tokens is 3.58). The view will plot the
   median top weight and mean entropy over 64 draws, and may show one draw's bars
   labelled as one example.
5. **npm**: typescript 5.9.3, vite 8.3.5, vitest 4.1.12, exact pins, as `../nnintro`
   and `../mutual`. A fresh resolve trips the npm/arborist `edgesOut` bug that
   `../nnintro`'s README documents, so the lockfile was made once with
   `npm install --legacy-peer-deps`; `npm ci` then installs cleanly. No `@types/node`:
   `tests/node-shim.d.ts` types the two Node calls the tests make.
