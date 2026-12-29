# Stage 3 — Act 1, and two domains rebuilt

Where this note and PLAN.md disagree, this note is newer. All numbers are held-out
test accuracy or test-set weights, mean over 3 seeds, unless noted.

## Why the domains changed

Act 1 draws arcs from the target to the tokens that attention weights. While building
it, I checked where the trained attention actually looks. The deciding tokens come from
each generator's new `evidence()` function: the reference stars, the decisive note, the
target word's own cue.

- **Image (astro):** more than half the weight lands on the reference stars in about 90%
  of examples. This is what Act 1 is meant to show.
- **Music and text (two senses):** both 100% accurate, but in only about half the
  examples. Both had learned a shortcut. The target narrowed the answer to two classes,
  so the model detected one class's cue and read its absence as the other. Text "spring"
  attends to *stream* when the sense is natural, but when it is human-made its cue
  *coil* gets 0.2% and the weight goes to *steel* and *crane*.
- **Training seed:** four seeds gave the same picture (music 45–59%, text 33–39% of
  display examples), so it is structural, not seed noise.

### The findability test, added to the gate

The gate now also requires that in each class, in at least 80% of test examples, the
deciding tokens get more than half of the weight the target puts on tokens other than
itself. The bar was set at 80% before any run, with the image's 93% and 94% in view.

- **First version:** it counted all of the weight.
- **Change, made after seeing a result:** the echoes target rightly matches itself (an
  echo has its source's pitch). It splits its weight about evenly, 0.47 on itself and
  0.46 on its source, with 0.07 on everything else. The first version failed it (23–33%)
  for looking at itself.
- **Why the change is safe:** the gate reports both measures. The change moved the other
  candidates by at most 16 points and passed none that had failed:

| candidate | >½ of all weight | >½ of weight off the target |
|---|---|---|
| music | 58% / 41% | 58% / 42% |
| two-sense text | 42% / 29% | 48% / 45% |
| astro | 92% / 89% | 95% / 90% |
| echoes | 26 / 30 / 33 / 23% | 100 / 100 / 99 / 100% |

### Audio: from melody to echoes

| attempt | margin | findable (worst class) | notes |
|---|---|---|---|
| melody, as shipped | +26.8 | 42% | the shortcut |
| decisive note accented ×1.8 | +22.8 | 43% | louder, but its pitch still sufficed |
| accent + 1–2 unaccented P−1/P−2 decoys | +24.6 | 28% | attention 94%; weight spread 0.29 source, 0.34 decoys, 0.35 others |
| echoes, 2 timbres, chroma features | +37.0 | 3% | "pitch match + is mellow": found the source only when mellow |
| echoes, 4 timbres, chroma features | +36.6 | 2% | attention 65%; odd overtones spread chroma, so a pure echo matched pure notes |
| **echoes, 4 timbres, pitch/harmonic features** | **+54.5** | **99%** | shipped |

The echoes design came from you. It mirrors the image: one property finds the source
(pitch, as a star's look finds the star) and another decides the class (timbre, as its
width gives the seeing). The two must also be kept apart in the features. Chroma tangled
them, so the frame descriptors became pitch on the pitch circle, the levels of
harmonics 2–5, energy and centroid. These are generic descriptors, the same for every
sound. With 2 timbres the model added a "mellow" bonus to its pitch match. With 4, that
trick would need three detectors in one 2-D query.

You worried that echoes would need position encoding. It doesn't: the match is by
content (pitch), and the gate trains with no position at all.

### Text: from two senses to four

| attempt | margin | findable (worst class) | notes |
|---|---|---|---|
| 8 words × 2 senses, as shipped | +23.6 | 45% | the shortcut |
| + 30% dictionary sentences in the corpus | +4.1 | 9% | sense information lost: attention 56% |
| + 10% dictionary sentences | +22.5 | 36% | |
| + category (25%) and dictionary (15%) sentences | +23.5 | 31% | |
| 6 or 4 words, fewer competitors | +3 to +19 | 41–53% | not crowding; uniform reached 96% with 4 words |
| 6 words × 4 senses | +31.0 | 47% | attention 84%: matching soft |
| **6 words × 4 senses + category and dictionary sentences** | **+49.7** | **91%** | shipped |

- **Why two senses can't work:** any two-sense word gives a shortcut, whatever the
  embedding: detect one sense, infer the other. With four senses per word, one in each
  shared category (music, sport, nature, money), the target word says nothing about the
  class, as an echo says nothing about its timbre. Alone sits exactly at chance (25.1%).
- **What the corpus structure adds:** category sentences ("choir tempo vinyl") give the
  embedding a category direction for the values to read. Dictionary sentences ("pitch
  choir funding") tie a word's cues together for the query to find.
- **One seed is weaker:** text attention per seed is 100.0, 100.0 and 91.25. The shipped
  model is seed 0, at 100%.
- **The display examples show the 9% honestly.** Example e4 ("record", sport) gives its
  cue *champion* 0.03 and still predicts correctly. The vitest check asserts the gate's
  claim (every class at least 80%, at least 6 of 8 display examples), not "every example".

### Learning-rate stops per domain

From random $W$, text now overshoots at 0.1 (loss 4.00 → 4.68) and diverges at 0.3
(16.65). Text's stops are the same ladder one decade lower: 0.003, 0.01, 0.03 give 3.87,
3.59 and 3.43. Audio and image keep 0.03, 0.1, 0.3. The snapshot already carried
`step.lr` per domain, so the schema is unchanged.

## Shipped now

- **Domains:** audio is echoes, with 4 classes and 8 display examples (2 per class).
  Text has 4 classes, 2 per class. The image is unchanged and retrains to identical
  weights.
- **Snapshot:** 1.98 MB, verified. `stage0.evidence` holds each class's findability rate.
- **Tests:**
  - pytest: 24. New ones cover the echoes guarantees (one echo in the target frame, its
    source is the evidence, the pitch matches exactly, no timbre in the echo) and label
    balance for any class count.
  - vitest: 82. New ones cover the Act 1 context traces against the goldens and the
    findability claim.

## Act 1

- **State:** Act 1's context mode is in the shared state and the URL hash
  (`#act1/image/e1/attention`). Hash parts after the domain are read by their form, so
  any can be left out. The mode defaults to Alone, where the story starts.
- **Model:** `model/context.ts` gives each mode's α onto the target and its prediction,
  checked against the goldens.
- **Context simulator** (`view/act1.ts`):
  - A line saying what settles the target's class in this domain. These are facts about
    the generator.
  - Four radio cards (native radios, so the arrow keys work). Each card shows:
    - its mode's prediction for this example, marked right or wrong, never by color alone;
    - its held-out test accuracy, as a neutral meter with a tick at chance;
    - how it weighs the tokens: 1/n, and the window size from the snapshot's radius.
- **Arcs** (`view/stream.ts`): an Act can hand the stream a row of weights. The stream
  draws:
  - an arc from each token to the target, with width and opacity growing with the weight;
  - a ring for the target's weight on itself.

  Weights under 1% draw nothing. They are redrawn when the token view changes size,
  which includes moving into a newly shown Act. Arcs bow upward over audio and text, and
  sideways between patches in the image. Over the always-dark sky field they use the
  dark-theme violet.
- **Prediction panel:**
  - the top weights onto the target, with the deciding tokens in bold;
  - the deciding token's share of all the weight and of the weight off the target;
  - the class probabilities, with the true class marked;
  - a takeaway line per mode;
  - for attention, the test-set findability range from the snapshot.

  When attention mostly misses the deciding token (text example 5, *record*), the panel
  says the example is one of the exceptions the test-set rate counts.
- **Token tooltips** show each token's kind where the snapshot has one ("galaxy",
  "clarinet F4", "echo of F4").
- **Echo labels:** an echo's label is its pitch in parentheses, `(F4)`, so the class can
  see it match its source `F4`. Audio frames are named by what they hold.

### Departures from PLAN.md §5.2

- Each mode's test accuracy is on its own card, not in the output panel. The card is
  where the comparison is made.
- The deciding token(s) and their share are named for every example. The snapshot
  already carried `evidence`, and the panel uses it.

### Checked in the browser (1440 px)

- **Image e1:** the arc runs from the reference star #8 into the target; 90% of the
  weight is on the star.
- **Audio e2:** a clarinet echo, 85% of the off-target weight on its source F4.
- **Audio e3:** the source overlaps another note's echo, and gets 80%.
- **Text e5:** uniform spreads 8% to every word. Under attention the miss note shows.
- Both themes; keyboard selection of the mode cards; no console errors.
- 82 vitest, 24 pytest; the typecheck and build are clean.
