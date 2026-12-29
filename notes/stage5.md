# Stage 5: Act 3, what is learned

## Model (`model/act3.ts`)

- **Weights per domain:** each domain keeps its own working W_Q, W_K and W_V for the
  session, starting from the pre-trained values. A domain switch shows that domain's own
  weights. Acts 1 and 2 always show the pre-trained model.
- **Provenance**, as in ../nnintro:
  - "Pre-trained", or "Random, seed N";
  - "Modified from … (N edits)";
  - "…, then N gradient steps".

  After steps, a further edit reads forwards: "Random, seed 12345, then 2 gradient
  steps, then 1 edit".
- **Edits:** repeated changes to one cell (typing, arrow keys or slider drags) count as
  one edit. Restore returns to the last loaded start, pre-trained or random.
- **`takeStep`:** one full-batch gradient step on the snapshot's step batch (256
  examples), with the readout held fixed. It reports the loss before and after.
- **`shuffleProof`:** uses a seeded derangement, so every token moves. It returns the
  target's weights in both orders, the largest mismatch after undoing the permutation,
  the change in z, and both predictions.

`tests/act3.test.ts` (10 tests) checks PLAN §9's promises:
- Next example changes X, Q, K, V and α, and leaves W deep-equal;
- Shuffle permutes α and z to within 1e-12 for every display example, and the
  prediction holds;
- a step from random weights lowers the batch loss at every learning-rate stop;
- provenance counts edits and steps, and Restore returns to the start.

## View (`view/act3.ts`)

- **Layout:** the stream and the Proof panel share the first row; both are about the
  input. Parameters and Transformation share the second, next to each other. Below
  1100 px, everything stacks.
- **Parameters:**
  - The provenance line, and the buttons Load pre-trained, Load random (seed N) and
    Restore.
  - The three matrices as grids of text inputs (8×2, or 16×2 for text). Each cell is
    filled with its matrix's hue: solid when positive, hatched when negative, and always
    showing its signed value.
  - Click a cell and type, press ↑/↓ (Shift for steps of 1), or drag the slider for the
    selected cell. Everything recomputes live.
  - The step control: three learning-rate radios from the snapshot and a Step button.
    The batch loss is shown before and after, as numbers, next to chance (ln of the
    number of classes).
  - When the weights already fit the batch, a line says a step will change almost
    nothing and suggests loading random weights (PLAN §11).
- **Transformation:**
  - X → Q, K, V as small heatmaps, using the same hatching convention. The target's row
    is outlined and the selected token's row dashed. The relations are written once
    below them.
  - The Q/K plane: every query as a small red dot, with the target's query as an arrow.
    Every key is a teal dot sized by its weight onto the target. Clicking a key selects
    it.
  - The target's prediction with the current weights.
- **Proof:**
  - **Next example:** a padlock line gives the number of stored weights (48, or 96 for
    text) and their provenance. It states whether they are unchanged since the last
    example: the weights are compared, not assumed equal. Then the n × n count of α,
    and the target's α row, which pulses when changed by a click (reduced motion turns
    the pulse off).
  - A line on the domain switch, with each domain's current provenance.
  - **Shuffle tokens:** the target's weights in the original order and in the shuffled
    order, with each shuffled bar labelled by its original position. Lines link the top
    three tokens across the two rows. Below: the measured mismatch, the change in z, and
    both predictions, with a pointer to position encodings.
  - The takeaway.
- **Arcs** on the stream show the current weights' α.

## Departures from PLAN.md §5.4

- **Shuffle is shown in the Proof panel**, not by reordering the stream. Redrawing a sky
  field or a clip in permuted order would misrepresent the data, while two rows of
  weights with their original positions show the equivariance directly.
- **Restore** returns to the last loaded start, not to an arbitrary earlier state.

## Checked in the browser (1440 px, both themes)

- **Audio, pre-trained:** loss 0.000, and the "already fit" hint shows.
  - Load random gives loss 6.49. Steps at η = 0.03: 6.49 → 6.36 → 6.24.
  - Typing 2.5 into W_Q[2, 1] gives "Random, seed 12345, then 2 gradient steps, then 1
    edit".
  - Next example: W unchanged. Shuffle mismatch: 0, with z off by 2e-16.
- **Text, random:** six steps take the loss from 4.00 to 2.10. 96 weights.
- **Image:** the shuffle moves the target from position 3 to 13, and the star still gets
  99%.
- No console errors from the app. 101 vitest and 24 pytest tests pass; the build is
  clean.

## Note for the class

From random weights the loss starts far above chance: 6.49 against 1.39 for audio. The
readout was trained on the pre-trained model's z, so random attention feeds it inputs it
has never seen. A few steps at the largest η bring it down quickly. That is the honest
consequence of holding the readout fixed, and worth saying aloud.
