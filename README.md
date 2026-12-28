# Attention Explorer

An interactive explorer of self-attention for UCI's *Neural Networks and Deep Learning*
course (Unit 4). `PLAN.md` is the design; `notes/stageN.md` record what each stage
measured and where it changed the plan.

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
| `id`, `candidate`, `title`, `summary`, `kind` | which domain (`audio` = echoes, `image` = astro, `text`) |
| `d`, `d_k`, `d_v`, `n` | embedding size (8; 16 for text), 2, 2, tokens per example |
| `layout`, `shape` | `seq` with `[n]`, or `grid` with `[rows, cols]` |
| `classes`, `chance` | class names; chance accuracy in % |
| `local` | `radius` and `neighbours[n][offsets]`: each offset's token index, `-1` outside |
| `test_acc` | held-out test accuracy (%) of each shipped mode |
| `stage0` | Stage 0's mean ± spread over 3 seeds per mode, the margin, and `evidence`: per class, the share of test examples whose deciding tokens get more than half of the weight off the target |
| `params.{alone,uniform,local,attention}` | `W_V` `[d][d_v]`, `readout` (`W1` `[d+d_v][hidden]`, `b1`, `W2` `[hidden][classes]`, `b2`); attention adds `W_Q`, `W_K` `[d][d_k]`; local adds `offset_logits` |
| `random` | a seeded random `W_Q`, `W_K`, `W_V` (Act 3's "Load random"; the readout is kept) |
| `examples[]` | `id`, `X` `[n][d]`, `target`, `label`, `tokens` (labels), `evidence` (the deciding tokens), `payload`; image and audio add `token_kind` |
| `step` | a 256-example training batch (`X`, `t`, `y`) and the domain's three learning-rate stops `lr` |
| `display` | image only: the asinh `stretch` |

Payloads: audio `{wav, sample_rate, samples_per_token}` (16-bit mono WAV under
`audio/`); image `{pixels [32][32], stretch, patch}` (raw pixels; display
`asinh(pixels / stretch)`); text has none beyond `tokens`.

Each mode computes `z_t = sum_j alpha_tj V_j` and classifies `relu([x_t, z_t] W1 + b1) W2 + b2`;
attention's `alpha_t = softmax(q_t K^T / sqrt(d_k))`. Golden fixtures
(`frontend/tests/fixtures/<id>.golden.json`) hold every trace, break and gradient the
tests check, computed in float64 from the snapshot's rounded values.
