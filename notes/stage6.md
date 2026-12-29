# Stage 6: publish

## Written

- **`.github/workflows/pages.yml`**, modeled on ../nnintro's:
  - runs on a push to `main`, or by hand;
  - runs `npm ci`, then `npm test`, then `npm run build`, and uploads `frontend/dist`;
  - runs no Python, so a push deploys the committed snapshot;
  - runs the tests before the build, because the golden fixtures certify the snapshot.

  Vite's base is the fixed `/attention/`, so no configure-pages step is needed. Pages
  must be set to "GitHub Actions" as its source in the repository's settings.
- **`CLAUDE.md`:** the project and its sibling family, the commands, the architecture of
  both halves, and the invariants that fail silently:
  - every number is computed;
  - the snapshot is written only by `publish`;
  - the gate includes findability;
  - the semantic colors and the neutral selection;
  - d_k = 2 is exact;
  - Act 2's query is the target's;
  - Act 3's weights are per domain;
  - nothing animates without a click.
- **`README.md`:**
  - the site URL and a paragraph per Act;
  - the URL hash format;
  - the deploy rule;
  - the schema, now with the per-domain `schema_version`, `random.seed`, and the
    token-label conventions (audio's `(F4)` echoes).
- **`PLAN.md`:** the layout tree matches the files, and the manual QA checklist covers
  everything built in Stages 3–5.
- **`types.ts`:** a stale comment ("token_kind: image only") is fixed.

## Checked

- **The CI job, simulated from a fresh clone of HEAD:** `npm ci` from the lockfile (no
  `--legacy-peer-deps` needed), then 101 vitest tests, then `npm run build`. `dist` is
  3.5 MB.
- **`vite preview` of that build:** the page, `data/manifest.json` and an audio WAV are
  all served under `/attention/` with the right content types.
- pytest: 24 passed.

## Left for the user

- Run the manual QA checklist (PLAN §9).
- Create the GitHub repository `attention` and push `main`. In the repository's
  settings, set Pages to deploy from GitHub Actions. The first push then deploys to
  <https://dkirkby.github.io/attention/>.
