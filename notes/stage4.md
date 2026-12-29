# Stage 4: Act 2, the formula

## Dependency

- KaTeX 0.19.1, the version data-model-loss pins, approved by the user.
- Installed offline from the local npm cache. It is 4.4 MB in `node_modules` and adds
  about 0.3 MB of fonts to the build.
- d3 was not needed: the plots are a few lines of SVG each.

## Model

`model/act2.ts` computes `pipeline(params, X, t, break, drag)`, the target's query taken
through the formula in order:
1. the scores;
2. the scale, unless broken;
3. the dragged score, which replaces one logit;
4. the softmax, unless broken;
5. the mix, of the values, or of the keys when broken.

`tests/act2.test.ts` (9 tests) checks it:
- unbroken and undragged, it equals the attention trace's target row (the goldens check
  that trace against PyTorch);
- with a break, it equals `breakTrace`;
- a dragged score keeps Σα = 1, moves its own weight in the direction dragged, and
  keeps the ratios of the other weights.

## View (`view/act2.ts`)

- **Query and key.** The query is always the target's, since the prediction is the
  target's. The selected token is the key under inspection. Clicking a key anywhere
  selects it: an arrow in the plane, a heatmap column, a bar, or a dot. The stream's
  arrow keys select it too.
- **Banner:**
  - the equation in KaTeX, each term wrapped by `\htmlClass` and colored by the theme
    variables, so a theme change needs no re-render;
  - five term chips (Query, Key, Scale, Normalize, Value) with a short gloss each.
  - **Hover-linking** both ways: a term or chip lights its card, and a card lights its
    terms. Focus does the same.
- **Break the math:** three toggle buttons, one break at a time, and pressing the active
  one turns it off. The banner strikes out the broken term with `\cancel`; for "K in
  place of V" the struck V is followed by a K. A line says what each break means, and
  every card recomputes.
- **1. Match:**
  - The target's q and every k in the plane, exact at dₖ = 2. The selected key's
    projection onto q is drawn, because the score is |q| times that length.
  - Labels for q, the selected key and the three highest-scoring keys. Each label steps
    aside when its spot is taken.
  - The formula line: q·k = |q| |k| cos θ, with the numbers filled in.
  - The full n×n score matrix: violet for positive, slate for negative. The target's row
    is outlined in ink and the selected column dashed; hovering a cell gives its value.
- **2. Scale:**
  - The trained model's top weight with and without the √2, both computed.
  - The stress test, boxed with a dashed border and the title "Stress test: random
    vectors, not the trained model". It has a dₖ slider (2 to 512, log stops) and a
    "divide by √dₖ" checkbox.
  - Two small line charts, median top weight and mean entropy, each showing both scale
    settings over all dₖ at once. Identity comes from dash style and labels at the line
    ends, not color. The current setting is marked, and a line of text reads it out.
- **3. Normalize:**
  - The weights as bars in token order, signed when the softmax is removed, with Σ shown.
  - A slider drags the selected key's logit, with a Reset button. The drag feeds card 4
    and the prediction. It resets when the domain, example or selected key changes, as
    PLAN §5.3 says.
- **4. Mix:**
  - The values (or keys, when broken) in the plane, exact at dᵥ = 2, sized by weight. The
    output z is their centre of mass, with lines from the top three.
  - The weighted sum written out.
  - The class probabilities and the verdict. When something is broken or dragged, the
    unchanged model's prediction is shown next to it.
- **Arcs** on the stream show the current weights, including a drag. With the softmax
  removed they are hidden, because the weights are no longer a distribution.

## Layout departures from the mockup

- The stream and the banner share the first row (two columns each), and the four cards
  share the second. With a full-width stream, the image field filled the first screen.
  Below 1100 px, everything stacks two to a row.
- Equation labels are chips under the equation rather than text under each term. That is
  robust at any width, and the chips take part in hover-linking.

## Checked in the browser (1100 px; the window would not resize wider)

- **Image e1:** q and the star's key at 44°; 90% of the weight on the star. The scale
  changes the top weight from 96% to 90%.
- **Audio e2:**
  - The source's key sits 2° from the query.
  - Removing the softmax gives signed bars with Σ = 4.13, and the prediction flips to
    flute.
  - Dragging the source's score down moves 84% of the weight onto the target itself,
    and the prediction falls to organ at 45%.
- **Text e2, dark theme:** K in place of V flips the prediction from music to money.
- **Stress test:** at dₖ = 512 unscaled, the median top weight is 1.00 and the entropy
  0.12 bits; scaled, the top weight stays near 0.27 at every dₖ.
- No console errors from the app. 91 vitest tests pass; the typecheck and build are
  clean.

## Known limits

- The compass arrows, heatmap cells and bars respond to the mouse only. Keyboard users
  select keys with the stream's arrow keys, and every card follows.
