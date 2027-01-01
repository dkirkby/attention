# Attention Explorer

> **This repository has moved and is archived.** The Attention Explorer now lives in
> [dkirkby/transformer](https://github.com/dkirkby/transformer), and the live page is
> <https://dkirkby.github.io/transformer/attention/>. What follows is kept as written.

An interactive explorer of self-attention for UCI's *Neural Networks and Deep Learning*
course (Unit 4): <https://dkirkby.github.io/attention/>. `PLAN.md` is the design;
`notes/stageN.md` record what each stage measured and where it changed the plan.
Students working alone can follow `WALKTHROUGH.md`, a guided tour of the three Acts
with a link to each state it describes.

Three Acts, as tabs, over three domains: echoes (audio), a sky field (image) and
ambiguous words (text).

- **Act 1, why attention:** the target token alone is ambiguous. Compare four ways to
  gather context: alone, a uniform average, a local window, and attention. Each has its
  own trained readout and held-out test accuracy.
- **Act 2, the math:** the target's query is followed through
  `softmax(QKᵀ/√dₖ)V`. Includes a scaling stress test on random vectors, a draggable
  score, and three "break the math" toggles.
- **Act 3, what is learned:** edit W_Q, W_K and W_V (a cell at a time, or a whole
  matrix ×0 or ×2), or take one gradient step. Then
  check that W stays fixed across inputs while α is recomputed, and that shuffling the
  tokens permutes α exactly.

The URL hash holds the state, so a link reopens a view, for example
`#act1/audio/e2/attention`, `#act2/text/e3/t5`, or `#act1/text/e2/target9` for a chosen target. Examples and tokens count from 1.

## Commands

```bash
uv sync                      # Python 3.12 environment from uv.lock
uv run attention gate        # Stage 0: does each candidate domain need attention? -> notes/stage0.json
uv run attention train       # final models -> data/models (~40 s)
uv run attention publish     # data/models -> frontend/public/data + frontend/tests/fixtures
uv run attention verify      # re-check the committed snapshot
uv run pytest

cd frontend
npm ci                       # see notes/stage1.md if a fresh `npm install` fails
npm test                     # the browser's math against the golden fixtures
npm run typecheck
npm run build                # -> frontend/dist, served under /attention/
```

Pushing `main` deploys: `.github/workflows/pages.yml` runs `npm ci`, `npm test` and
`npm run build` and publishes `frontend/dist`. No Python runs in CI, so the site shows the
committed snapshot.

`data/` is working output and is not committed. The snapshot in `frontend/public/data`
is committed and written only by `publish`; never edit it by hand.

## Snapshot schema (version 1)

Written by `src/attention/export.py`, mirrored by `frontend/src/model/types.ts`; change
all three together. Matrices are row-major and use the `x @ W` convention.

`manifest.json`: `schema_version`, `torch`, `domains` (`["audio", "image", "text"]`), and
`files`, a SHA-256 per file.

`<id>.json`, one per domain:

| field | meaning |
|---|---|
| `schema_version` | the snapshot schema version, as in the manifest |
| `id`, `candidate`, `title`, `summary`, `kind` | which domain (`audio` = echoes, `image` = astro, `text`) |
| `d`, `d_k`, `d_v`, `n` | embedding size (8; 16 for text), 2, 2, tokens per example |
| `layout`, `shape` | `seq` with `[n]`, or `grid` with `[rows, cols]` |
| `classes`, `chance` | class names; chance accuracy in % |
| `local` | `radius` and `neighbours[n][offsets]`: each offset's token index, `-1` outside |
| `test_acc` | held-out test accuracy (%) of each shipped mode |
| `stage0` | Stage 0's mean ± spread over 3 seeds per mode, the margin, and `evidence`: per class, the share of test examples whose deciding tokens get more than half of the weight off the target |
| `params.{alone,uniform,local,attention}` | `W_V` `[d][d_v]`, `readout` (`W1` `[d+d_v][hidden]`, `b1`, `W2` `[hidden][classes]`, `b2`); attention adds `W_Q`, `W_K` `[d][d_k]`; local adds `offset_logits` |
| `random` | `seed` and a seeded random `W_Q`, `W_K`, `W_V` (Act 3's "Load random"; the readout is kept) |
| `examples[]` | `id`, `X` `[n][d]`, `target`, `label`, `tokens` (labels), `evidence` (the deciding tokens), `others` (the other tokens that could be the target, each with its own `target`, `label` and `evidence`; empty for image), `payload`; image and audio add `token_kind`. Text's `payload.written` is true for the sentences written to be read and false for the one random sentence. The image's holds raw `pixels`, `sharp` (the same objects with no noise and a blur of half a pixel, for display only), `seeing` (the real blur's sigma in pixels), `stretch` and `patch` |
| `step` | a 256-example training batch (`X`, `t`, `y`) and the domain's three learning-rate stops `lr` |
| `display` | image only: the asinh `stretch` |

Token labels: image `#1`…`#16`; audio the note that starts in the frame (`F4`), an echo
as its pitch in parentheses (`(F4)`), or `·` for silence; text the word itself.

Payloads: audio `{wav, sample_rate, samples_per_token}` (16-bit mono WAV under
`audio/`); image `{pixels [32][32], stretch, patch}` (raw pixels; display
`asinh(pixels / stretch)`); text has none beyond `tokens`.

Each mode computes `z_t = sum_j alpha_tj V_j` and classifies `relu([x_t, z_t] W1 + b1) W2 + b2`;
attention's `alpha_t = softmax(q_t K^T / sqrt(d_k))`. Golden fixtures
(`frontend/tests/fixtures/<id>.golden.json`) hold every trace, break and gradient the
tests check, computed in float64 from the snapshot's rounded values.
