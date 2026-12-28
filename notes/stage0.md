# Stage 0 — is attention really needed?

`uv run attention gate` → `notes/stage0.json` (27 December 2026; 60 s on 10 cores).
Every number below is from that file unless marked as an exploratory run. Splits: 16,000
train / 2,000 val / 4,000 test, with fixed data seeds; 3 training seeds; d_k = d_v = 2;
**no position dims** (p = 0); d = 8 for audio and image, **d = 16 for text**; 60 epochs of
Adam (lr 3e-3, cosine decay), batch 256.

## Results (held-out test accuracy, %, mean ± spread over 3 seeds)

| candidate | d | alone | uniform | local (best) | attention | margin | verdict |
|---|---|---|---|---|---|---|---|
| heartbeat | 8 | 65.6 ± 0.1 | 68.4 ± 0.2 | 94.1 ± 0.9 (±2) | 68.8 ± 0.7 | −25.3 | **fail** |
| music | 8 | 49.5 ± 0.2 | 73.2 ± 2.5 | 59.6 ± 0.6 (±2) | 100.0 ± 0.0 | +26.8 | **pass** |
| astro | 8 | 63.9 ± 0.2 | 73.3 ± 0.3 | 65.7 ± 0.1 (3×3) | 93.9 ± 0.1 | +20.5 | **pass** |
| text | 16 | 50.5 ± 0.0 | 76.4 ± 1.5 | 64.1 ± 0.3 (±2) | 100.0 ± 0.0 | +23.6 | **pass** |

Chance is 50 everywhere. Margin = attention − max(uniform, best local); the bar is +15.

**Shipping: audio = music, image = astro, text = text.**

## Reading

- **Heartbeat fails, as suspected.** The evidence for S1 vs S2 is the timing of the
  neighbouring sounds, and a ±2-frame window gets 94.1. In the earlier run *with* position
  dims, attention matched it (94.1) only by using them (68.6 without), i.e. by doing a local
  window's job; without them it is at 68.8.
- **Music passes by +27.** One key-defining note, anywhere among shared-pitch
  distractors, is what a content query finds and an average dilutes.
- **Astro passes by +20.5**, with attention (93.9) close to the 95.0% ceiling a classifier
  reaches when told the true seeing (exploratory, measured before cosmic rays were added).
- **Text passes by +23.6, but only at d = 16.** See "Where this changed the plan", item 5.
- **Position dims are gone.** In the run with p = 2 they mattered only for heartbeat
  (+25.5), the candidate that failed; for music, astro and text the effect was 0.0, −0.7
  and 0.0. Position encodings will be taught separately, after this tool.

## Where this changed the plan

1. **The content embedding is task-agnostic, not learned jointly** (PLAN.md §3.3 said
   "learned jointly, then frozen"). Whitened PCA of the token features (audio, image) or
   an SVD of word co-occurrence (PPMI) in a separate background corpus (text), fitted
   before any mode is trained. Reason: an embedding trained with a mode can learn to zero
   out distractors before they are averaged, which makes "uniform average" a different,
   stronger model than the one Act 1 describes, and gives each mode a different X. With
   one fixed X, all four modes see the same tokens, which is also what Act 1 displays.
2. **No position dims** (PLAN.md §3.1 had p of d), at the user's decision after the
   p = 2 run above.
3. **Two local windows for sequences**, ±1 and ±2, compared against the better one; 3×3
   for the grid. ±2 is the stronger baseline everywhere.
4. **Astro changed three times**, each for a measured reason:
   - *Target too faint.* Given the true seeing, a classifier reached only 85.2%, so
     attention (83.1 then) had no room. Target flux 60–120 → 150–250: ceiling 95.0%, target
     alone still ~60%. Reference stars brightened (150–300 → 300–600) to stay distinct.
   - *The average read the seeing off the one bright star* (uniform 85.4 vs attention 93.3,
     exploratory): dividing by 16 is only a scale factor unless other patches add comparable
     variance to the same features. Added 0–4 **cosmic-ray hits** per image (sharp pixels
     the seeing never blurs, as on real detectors) and widened the galaxies' flux (100–800)
     and count (2–10). Margin +16.9 (with p = 2), +17.0 (p = 0).
   - *Raw pixels let cosmic rays dominate the PCA.* Features are now **asinh(pixels / 10)**,
     the stretch astronomers display images with. Margin +17.0 → +20.5 (exploratory: a = 3
     gave +17.0, a = 30 gave +20.8). The browser can show the same stretch.
5. **Text changed twice, and needs d = 16:**
   - *8 ambiguous words instead of 4*, at the user's request. At d = 8 every mode,
     attention included, fell to chance: the co-occurrence SVD's top 8 directions
     (singular values ≈ 9) encode which word a cue belongs to, and the sense directions
     come next (≈ 5.8), so 8 dims carry no sense at all. 8 words × 2 senses need ~16 dims.
   - *3–4 competing ambiguous words per sentence instead of 1–2.* With linear V, a plain
     average acts as a majority vote among the cues in the sentence, which the target's own
     cue usually wins against one or two others. Exploratory margins: 1–2 others at d = 16,
     +11.1; 3–4 others, +23.6 (adopted); 4–5 others, +25.9.
   - *d = 8 cannot work* (exploratory): 4 words at d = 8 gave +4.2 with 1–2 competitors,
     and 0.0 with all 3 others present (the average is then perfect).
6. **60 epochs are needed.** At 20, astro's attention reached 79.1 and failed.

## Open for the user

- Whether text may use d = 16 (W grids 16×2 instead of 8×2), or whether all domains
  should share one d.

## Revised in Stage 3 (28 December 2026)

`notes/stage0.json` was regenerated with two changes, described in `notes/stage3.md`:

- **A findability test in the gate.** In each class, in at least 80% of test examples,
  the deciding tokens must get more than half of the weight the target puts on other
  tokens.
- **Two rebuilt domains.**
  - **Audio** is now **echoes**, replacing the melody: what made the echo in the target
    frame? The answer is one of four timbres.
  - **Text** now has six words with **four senses** each, one per shared category, and a
    richer background corpus.

| candidate | margin | findable (worst class) | ships |
|---|---|---|---|
| echoes | +54.5 | 99% | audio |
| astro | +20.5 | 90% | image |
| text (four senses) | +49.7 | 91% | text |
| music | +26.8 | 42% | no: the model reads the absence of a key's note |
| heartbeat | −25.3 | — | no |
