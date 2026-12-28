# Stage 2 — the shell

Where this note and PLAN.md disagree, this note is newer.

## What exists

- `frontend/src/state.ts`: the one session state (act, domain, example, token), its
  consistency rules (a new domain starts at its first example; a new example starts on
  its target; switching Act keeps everything), the `Store`, and the URL hash.
- `frontend/src/view/shell.ts`: title, the three Act tabs (arrow keys move between
  them), the theme toggle, and the domain strip: domain buttons, an example stepper
  ("Example 4 of 8"), and a one-line summary from the snapshot.
- `frontend/src/view/stream.ts`: the token stream used across Acts, with one instance
  that each Act mounts in its first panel.
  - **Image:** the 32×32 field drawn with the features' own asinh stretch (black at
    −2σ of the noise), with the 4×4 patches as buttons over it.
  - **Audio:** the waveform drawn from the same WAV that plays, with note boundaries
    and names. There are two buttons, "Play melody" and "Play selected note", and a
    playhead during playback.
  - **Text:** the words as chips, in the stored order.
  - **$X$ bars:** each token's $d$ numbers as a column vector of bars left or right of
    an axis, with the exact values in each column's tooltip.
  - **Collapse animation:** on a domain click, each raw token flies into its $X$ column
    (about 0.9 s in all). It never runs on load or on a hash change, and it is off
    under reduced motion.
- `frontend/src/view/acts.ts`: each Act's heading, question and panel frame, with
  placeholders that Stages 3–5 replace.
- `frontend/src/model/wav.ts`: reads 16-bit mono PCM WAV files and computes the
  waveform envelope. It doesn't use the DOM.
- `frontend/tests/shell.test.ts`: 19 tests.
  - Hash round-trip over every reachable state, and per-part fallbacks.
  - The state rules and the store.
  - Every WAV matches its payload: sample rate, and one slot of samples per note.
  - The loudest clip peaks at 0.9.
  - The sky stretch is monotone and uses the full gray range.
  - vitest total: 71 tests. Typecheck and build are clean.

No new dependency was needed. The views are plain DOM, SVG and canvas. KaTeX, which
Act 2's equation needs, and d3, if wanted, are still to be asked about.

## Palette validation (PLAN.md §6)

The dataviz skill's validator was run with `--pairs all`, because Q, K, V and α appear
together, on both nnintro surfaces in each theme (light `#fafcfe` / `#eff2f6`, dark
`#101419` / `#1a2026`).

| | Q | K | V | α |
|---|---|---|---|---|
| light | `#ec4647` | `#00b0a8` | `#f2a600` | `#6a4ce2` |
| dark | `#f0606f` | `#00a8a0` | `#d28e05` | `#9887ef` |

- **PLAN's original hues failed.** Coral `#F97316` against amber `#F59E0B` gave a
  normal-vision ΔE of 9.6, below the floor of 15, so even full color vision can barely
  tell them apart. Q moved toward red.
- **Light theme.** Every check passes. Worst CVD ΔE is 13.1 (K–Q, deutan) and worst
  normal-vision ΔE is 21.8. K and V sit below 3:1 contrast on the surface (2.4 and
  1.8), so the relief rule applies: every K or V mark carries a label or a value.
- **Dark theme.** Every check passes, with worst CVD ΔE 8.1 and normal-vision ΔE 16.0.
  The reference ramp's red `#eb6263` sat too close to amber (ΔE 14.4), so Q moved to
  `#f0606f`. The reference aqua `#00a888` gave Q–K a CVD ΔE of 7.1, so K moved to
  `#00a8a0`.
- **X slate** is the neutral of the set and is checked for contrast only: 4.2–4.6 in
  light and 6.4–7.2 in dark.
- **Selection and pressed states** are the neutral glow (ink in light, white in dark),
  never a hue. nnintro's green accent wasn't reused, because here it would read as K.

## Decisions and corrections

- **Hash numbering.** The hash uses the numbers shown on screen:
  `#act2/audio/e4/t7` is example 4 of 8, token 7. The first version counted examples
  from 0 (the snapshot ids e0–e7) and tokens from 1, so `e5` showed as "Example 6 of 8".
- **$X$ bar scale.** Each domain's bars are scaled to the 98th percentile of $|X|$.
  The whitened image features have rare components near 12 against a 98th percentile
  of 2.5, which flattened every other bar. Longer bars are clipped with an ink cap, and
  the tooltip and the ARIA label give the scale.
- **Example stepper.** Added to the domain strip, because the hash carries the example
  and Act 1 needs a way to change it. Act 3's "Next example" will use the same state.
- **Theme.** The page follows the system until the toggle is clicked. The choice is
  remembered in `localStorage` on this browser.
- **Hash updates** use `history.replaceState`, so a lecture's many clicks don't fill
  the back button. A pasted or edited hash sets the state through `hashchange`.
- **Text order** is still the stored order (§11).

## Checked in the browser

These were checked at 1100 px wide, which uses the narrow-window layout:
- All three domains render, in both themes.
- The collapse animation runs on a domain click and leaves no ghosts behind.
- Arrow keys move the selection: down then right goes from patch #3 to #8.
- The selection survives an Act switch, and a pasted hash restores the full state
  without animating.
- The console shows no errors.

Two things weren't checked:
- **Audio playback** makes sound, so I didn't trigger it. It is in the manual QA
  checklist.
- **The full three-column Act layout** needs a window wider than 1100 px.
