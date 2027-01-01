# Stage 9: changes from the instructor's review

Group 1: fixes that need no retraining. The snapshot is unchanged.

- **Subscripts** under the embedding bars were cut off by about 3 pixels in every domain. The
  drawing is taller.
- **Equations in the walkthrough** showed stray commas and exclamation marks on GitHub, whose
  Markdown drops the backslash of `\,` `\!` and `\;` before the math is typeset. They are gone,
  and a vitest case keeps them out.
- **Arc opacity** was scaled to the largest weight, so a uniform 1/16 was drawn fully solid. It
  now follows the weight itself and is solid from one half up. Over the sky the faintest arcs are
  drawn stronger than over sound and text, or they vanish against it.
- **The break-the-math buttons** moved by up to 42 pixels (64 in a narrow window). Removing the
  softmax dropped the arcs and the space kept for them, and the note under the buttons wrapped
  to a different number of lines. The arcs' space now stays, and all the notes are laid out in one
  place with one visible.
- **The score matrix** is blue for positive, brown for negative and neutral at zero, with a key,
  in place of gray with hatching. The pair passes the palette checks in both themes. Every hue
  not already taken is close to some role color for some readers: blue against α's violet is ΔE 6.3
  (light) and 5.3 (dark), and brown against Q's red is 5.7 and 9.9. The key and the separate plot
  carry the meaning.
- **The sky image.** The brightest pixel set white, so one cosmic ray (up to 940, against about 40
  for a star) left every galaxy nearly black. White is now the brightest pixel outside the
  cosmic rays' patches, and the display stretch is 3, not the features' 10. Features keep 10: at 3
  attention's margin over the uniform average fell from 20.5 points to 17.0.

## Group 2: one echo delay per clip

Each note used to draw its own delay (3 to 10 frames). Now a clip draws one delay and all its
echoes follow it, as from one distant wall. It is more physical, and the task is the same: the
delay changes from clip to clip and the vectors carry no position, so the source is still found
by its pitch. Two echoes can no longer land in one frame.

The gate, over three seeds:

| | alone | uniform | local ±1 | local ±2 | attention | margin | findable, per class |
|---|---|---|---|---|---|---|---|
| A delay per note (before) | 26.1 | 45.4 | 26.5 | 25.4 | 99.9 | +54.5 | 99-100% |
| A delay per clip | 24.3 | 44.6 | 24.4 | 24.9 | 99.9 | +55.3 | 100% |

- Audio was retrained and its eight display clips are new. Retraining gave the image and text
  models back exactly: their snapshot files did not change.
- **The opening clip** (`OPENING_CLIP` in `export.py`) is chosen, not the first of the split. In the
  first clip alone and uniform both guess right by luck, which hides the problem Act 1 is about. In
  this one all three are wrong, as each is on over half of the test clips, and uniform's error has a
  visible cause: three brass notes against one clarinet. The cards' test accuracies are the
  evidence.
- **Act 3's ×0 step now uses example 4.** With W_Q = 0 the opening clip still comes out right, by
  luck.
- The walkthrough asks why the model can't simply look back by the clip's delay.

## Group 3: choosing the target

Each example had one fixed target, and clicking a token only selected it; the page never said
so. A selected token that could be the target now offers **Make this the target**, and a line
under the embedding bars names the possible targets or says why there are no others.

- **Which tokens.** Those the generator would have allowed, with a known class: in audio, another
  frame that holds one echo and nothing else; in text, another ambiguous word whose cues name one
  sense. `publish` writes them as `others`, each with its label and evidence. A sky field has one
  faint compact source, so it has none.
- **How many.** Audio: 10, in seven of the eight clips. Text: 6, in examples 2, 4 and 8. The
  trained attention model classifies all 16 correctly.
- **How it works.** `currentExample` returns the same example with the chosen target, answer and
  evidence, so every view and every number follows without a special case. Nothing is retrained.
- **In the address** as `/target9`, so a slide can link to it. A new example starts on its own target.
- The walkthrough's "same sentence, another target" now uses the button.
