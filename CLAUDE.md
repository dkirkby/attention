# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

An interactive browser explorer of **self-attention** for UCI's *Neural Networks and Deep
Learning* course (Unit 4), for students with a science background. It is part of a family
of sibling tools in `../` (nnintro, data-model-loss, infoplane, mutual, cnndemo, ntk,
polyfit). Match their conventions before inventing new ones; the lectures repo is
`../../lectures`.

The idea is **modality independence**: once a stream is tokenized, attention does the same
thing to audio, an image, or text. There are three Acts, as tabs:
1. **Why attention:** four ways to gather context, compared on one task.
2. **The math:** one query followed through the formula.
3. **What is learned:** only W_Q, W_K, W_V are stored; α is computed per input.

## Status

Stages 0–5 are done, Stage 6 (publish) awaits the manual QA checklist, and Stage 7
added `WALKTHROUGH.md`, the student guide, with the changes it called for. `PLAN.md` is the design;
`notes/stageN.md` record what each stage measured and where it changed the plan. Where
the notes and the plan disagree, the notes are newer. Read `PLAN.md` before changing
scope: its boundaries are settled decisions, not defaults.

## Commands

```bash
uv sync                      # Python 3.12 environment from uv.lock
uv run attention gate        # Stage 0 check of every candidate domain -> notes/stage0.json (minutes)
uv run attention train       # final models -> data/models (~40 s)
uv run attention publish     # -> frontend/public/data (the committed snapshot) + frontend/tests/fixtures
uv run attention verify      # re-check the committed snapshot
uv run pytest                # pipeline tests, ~10 s

cd frontend
npm ci                       # a fresh `npm install` needs --legacy-peer-deps (notes/stage1.md)
npm run dev                  # http://localhost:5173/attention/
npm test                     # vitest: goldens, gradient, properties, Act 2/3 models
npm run typecheck
npm run build                # -> frontend/dist
```

No linter or formatter, matching the siblings. **No automated browser tests**: check
views by running the dev server and looking, in both themes.

Pushing `main` deploys: `.github/workflows/pages.yml` runs `npm ci`, `npm test` and
`npm run build`, and publishes `frontend/dist` to <https://dkirkby.github.io/attention/>.
**No Python runs in CI.** The site's numbers are whatever `frontend/public/data` holds at
that commit.

## Architecture

There are two halves, joined by the snapshot contract in `README.md` ("Snapshot schema").
`src/attention/export.py` and `frontend/src/model/types.ts` mirror it; change all three
together.

**The pipeline** (`src/attention/`) runs offline in PyTorch:
1. `domains/` holds the seeded generators. echoes (audio), astro (image) and text ship;
   heartbeat and music are kept as the Stage 0 record. Each domain module has
   `evidence()`, which marks the tokens that decide the label.
2. `tokenize.py` builds the task-agnostic embeddings X.
3. `model.py` has the four context modes and the readout.
4. `gate.py` runs the Stage 0 check, `train.py` the final models, `export.py` writes the
   snapshot and goldens, and `cli.py` provides the commands.

**The browser** (`frontend/src/`):
- `model/` holds all the math and imports nothing from the DOM:
  - `attention.ts` is the forward pass and the break toggles: the source of truth,
    checked against the PyTorch goldens;
  - `gradient.ts` is the analytic gradient, checked against PyTorch and finite
    differences;
  - `stress.ts` is the scaling stress test (random vectors);
  - `context.ts` (Act 1), `act2.ts` (the pipeline with a dragged score) and `act3.ts`
    (weights, provenance, step, shuffle proof).
- `state.ts` is the one session state (act, domain, example, token, Act 1 mode), kept in
  step with the URL hash (`#act2/text/e3/t5`, `#act1/audio/e2/attention`). Views
  subscribe to the store and never talk to each other.
- `view/`:
  - `shell.ts` (tabs, domain strip, theme) and `acts.ts` (each Act's panel frame);
  - `stream.ts`: the one token stream, mounted in whichever Act is showing, which draws
    the α arcs an Act hands it;
  - `act1.ts`, `act2.ts`, `act3.ts`;
  - `tokens/` (the sky field, the clip, the sentence) and `svg.ts`.

## Invariants that are easy to break

- **Every number shown is computed** from the snapshot or by `model/`, never written
  into a view. A sentence that depends on a number, such as "the scale barely matters",
  computes the number and says it. When an example contradicts the general claim (text
  e8: attention misses its cue), the UI says so rather than hiding it.
- **The snapshot is written only by `uv run attention publish`.** Never edit
  `frontend/public/data` or the fixtures by hand. After any pipeline change, run
  `train`, `publish` and `verify`, and expect a vitest failure if the browser's math
  drifts.
- **A domain ships only if it passes the Stage 0 gate** (PLAN §3.4): attention must beat
  uniform and the best local window by at least 15 points, *and* be findable (the
  deciding tokens get more than half of the off-target weight in at least 80% of test
  examples, per class). If a change makes a domain fail, stop and report; don't tune
  until it passes. Record every generator change and its reason in the stage notes.
- **The semantic colors** live once, in `styles.css`, as custom properties redefined for
  dark mode: Q red, K teal, V amber, α violet, X slate. They were validated pairwise in
  both themes (`notes/stage2.md`). Amber means only V. **Selection is a neutral glow**,
  never a hue. K and V marks carry a label or value, because they sit below 3:1 contrast
  in light mode. Negative weights are hatched, not a second hue. The score matrix S takes
  no role hue, because it is not yet α: a diverging blue/brown pair of its own (`--score-pos`,
  `--score-neg`), with a key beside it.
- **d_k = d_v = 2**, so the Q/K and V planes are exact, not projections. Don't add a
  projection step.
- **The target can be changed** to another token the generator would have allowed (`others` in the
  snapshot). Views must read the example through `currentExample` (`model/target.ts`), never
  `dom.examples[...]`, or they answer about the wrong token. `aim` is in the hash as `/target9`,
  and resets with the example.
- **Act 2's query is always the target's**, because the prediction is the target's. The
  selected token is the key being inspected. The dragged score and the break toggle are
  view state, not in the hash.
- **Act 3's weights are per domain and per session**; Acts 1 and 2 always show the
  pre-trained model. Provenance follows nnintro's wording. Text's learning-rate stops are
  a decade lower than the others' (0.003, 0.01, 0.03), because 0.1 overshoots from
  random W.
- **Nothing animates without a click.** Reduced motion turns animation off.
- **The audio opens on a chosen clip** (`OPENING_CLIP` in `export.py`): one where alone, uniform
  and local are all wrong. After any change to `echoes.py`, choose it again and re-read the
  walkthrough's audio steps.
- **Text's display examples are written, except the last** (`WRITTEN_TEXT` in `export.py`):
  readable sentences from the generator's own words, each with cues for one sense of its
  target only. The models are trained and tested on the random sentences, and the page says
  so. Neighbouring examples must not share a sentence: Act 3's "Next example" claims that
  X, Q, K and V all change.
- **The sky's display stretch is stronger than the features'** (asinh at 3, not 10), and white is
  the brightest pixel outside the cosmic rays. The page says so.
- **An arc's opacity is the weight itself**, never its share of the largest weight.
- **No `\,` `\!` `\;` or `\:` in `WALKTHROUGH.md`'s math:** GitHub drops the backslash.
- **The sky's sharp view is for display only** and gives away the answer: it starts off, and
  goes off at every new example. No number is computed from it.
- **`WALKTHROUGH.md` quotes examples and numbers** from the current snapshot, and
  `frontend/tests/walkthrough.test.ts` checks its links, numbers and control names. When it
  fails, fix the prose and the test together; claims the test can't compute still need
  re-reading.

## Conventions

- Commit only when the user asks. Ask before adding any dependency, naming it and its
  size. Exact pinned versions: typescript 5.9.3, vite 8.3.5, vitest 4.1.12, katex 0.19.1.
- Torch is pinned to the lectures repo's version, and seeding uses
  `torch.random.fork_rng`.
- `screenshot*.jpeg` are the design mockups and are gitignored; don't commit
  screenshots.
