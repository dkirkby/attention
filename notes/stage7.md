# Stage 7 — student walkthrough

29 December 2026. `WALKTHROUGH.md` is a self-paced tour of the three Acts for a student
working alone, with a link to the exact state of each step. Every example, prediction
and number it quotes was computed from the committed snapshot with the browser's own
`model/` code (run as throwaway vitest files, not kept).

## What writing it showed, and the changes made

1. **The opening screen didn't show the problem.** The default was image e1, where all
   four modes are right. It is now audio e1 (`DEFAULT_STATE` in `state.ts`): only
   attention is right, because the echo's source (frame 2) is one frame beyond the ±2
   window of the target (frame 5).
2. **×0 and ×2 per matrix in Act 3** (`scaleMatrix` in `model/act3.ts`, one edit each).
   W_Q ×0 makes every score exactly 0 and α exactly 1/n, Act 1's uniform weights; Act 3
   then says so in a computed line. From there one step at η = 0.1 takes the audio
   batch loss from 5.035 to 0.723 and audio e1 back to flute. ×2 doubles every score.
   Before, the experiment meant typing 16 zeros (32 for text).
3. **Found but wrong (Act 1).** Image e7: the stars get 100% of the weight off the
   target, yet attention predicts galaxy (87%) for a star. The panel now says that
   attention found the deciding tokens and the readout still erred, as it already did
   for the opposite case (text e5).
4. **Loss above chance (Act 3).** After Load random the audio loss is 6.49 against
   ln 4 = 1.39. A computed hint explains that the kept readout is confidently wrong.
5. **Acts 1 and 2 keep the pre-trained model.** Act 3 now says so whenever its weights
   are not the pre-trained ones.
6. **Bridges.** Each Act ends with a sentence and a Next button (Act 3: a link to the
   walkthrough); the header links to the walkthrough on GitHub.
7. **Neutral score heatmap (Act 2).** S used violet, α's hue, for positive scores and
   slate (X's) for negative ones. Scores are not yet weights: they are now neutral ink,
   hatched when negative, matching the rule for negative values elsewhere.

## Checks

- vitest: 107 tests, including new ones for ×0 (exact uniform α, one edit, a step lowers
  the loss) and ×2 (scores double, other matrices untouched, snapshot untouched).
- Dev server, both themes: the default opens on `#act1/audio/e1`; Next moves to Act 2;
  image e7's note; the neutral S heatmap; W_Q ×0 then Step at 0.1 shows 5.035 → 0.723
  and flute. No console errors.
