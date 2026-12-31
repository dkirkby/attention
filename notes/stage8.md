# Stage 8 — changes that follow the Tokens Explorer's review

31 December 2026. `../tokens` was revised after a review of its walkthrough. This stage makes
the changes that apply here too. Nothing was retrained.

## Readable text examples

The eight text examples were the generator's word salad. Seven are now written to be read, and
the eighth is one of the random ones.

- **Same words, same vectors.** `WRITTEN_TEXT` in `export.py` uses only the generator's
  vocabulary, at its length of 12 words. `publish` refits the word vectors from the seeded
  background corpus and refuses to go on unless they reproduce the trained models' X.
- **One sense cued per target**, checked in `tests/test_export.py`.
- **Easier than the test set.** Random sentences hold four or five ambiguous words, each with
  its own cue; the written ones hold one or two. The page says which kind each example is and
  what the accuracies were measured on.

| Example | Target | Alone, uniform, local | Attention |
|---|---|---|---|
| 1 the gymnast saw the tenor record a small album by the piano | record: music | all wrong | album 82% |
| 2 the gymnast saw the jeweler with a diamond ring near the bar | bar: sport | all wrong | gymnast 96% |
| 3 we saw the big tide by the sand bar near the lagoon | bar: nature | local wrong | lagoon 36%, sand 33%, tide 28% |
| 4 (the sentence of 2) | ring: money | alone, uniform wrong | diamond 53%, jeweler 47% |
| 5 the singer saw the accountant and then there was a small pitch | pitch: music | uniform, local wrong | singer 92% |
| 6 the investor saw the gymnast and then there was a small pitch | pitch: money | all wrong | investor 40%, itself 56% |
| 7 the climber saw the glacier and the peak of the old range | range: nature | all wrong | peak 60%, glacier 37% |
| 8 random | record: sport | alone, local wrong | misses *champion* (3%), still right |

- "Alone" is near 26% for every class, so its right or wrong answer means nothing.
- Example 8 is the first sentence of the random display split whose cue attention misses. All
  three misses among its 64 are *record* in the sport sense, and all three are still classified
  correctly.
- Examples 2 and 4 were first placed side by side. A vitest case failed: Act 3's "Next example"
  shows X, Q, K and V all changing, and with a shared sentence they don't. They are now apart,
  and the test covers every neighbouring pair.

## Perfect seeing, with labels (sky image)

A switch under the image shows the same objects with no noise and almost no blur, and names
them, the target included. A target galaxy is only 0.6 to 1.2 pixels wide before the air blurs
it by up to 2, so the real image hides the answer; the sharp one shows why a bright star is
needed.

- **How it is made.** `sharp_display` in `export.py` runs the generator again with the same seed,
  zero noise and a blur of 0.5 pixels (any narrower and light falls between the pixel centres).
  It draws the same random numbers whatever their scale. `publish` checks the kinds and labels
  against the trained bundle, and a pytest case checks that every target galaxy comes out wider
  than every target star. X, the models and everything else in `image.json` are unchanged.
- **Off by default, and off again at every new example,** because it gives away the answer. It
  stays on across the Acts. It is not in the address.
- The tooltips and the target's own name still say "target".

## Smaller changes

- "patchs" is now "patches" (`tokenNouns`).
- The stream links to the Tokens Explorer where it says each token becomes a vector, and the
  walkthrough hands over from that tool's *ring* puzzle.
- `frontend/tests/walkthrough.test.ts` checks the walkthrough's links, numbers and control
  names. The one quoted number it showed to be loose was the scaled stress test's top weight,
  which runs from 0.24 to 0.27, not "near 0.27".

## Not changed

- **Selection stays neutral.** The Tokens Explorer's magenta passes beside this tool's colors in
  light mode and fails in dark: ΔE 4.8 from K's teal for a deuteranope, and 14.9 from Q's red
  in normal vision.
- **Audio** already names its notes and echoes, and tokens could already be clicked.
