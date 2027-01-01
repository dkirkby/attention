# Attention Explorer: a guided walkthrough

This walkthrough takes you through the [Attention Explorer](https://dkirkby.github.io/attention/)
one step at a time. It is written for a student working alone, before or after the
lectures "Why Attention?" and "Self-Attention From Scratch". Allow about an hour.

The explorer asks three questions, one per tab:

1. **Why attention?** What problem does it solve that simpler ways of gathering
   context cannot?
2. **The math.** How does the formula
   $\mathrm{softmax}\left(QK^\top/\sqrt{d_k}\right)V$ compute that answer?
3. **What is learned?** Which parts are trained and stored, and which are recomputed
   for every input?

Each section below builds on the one before. Every step has a link that opens the
explorer in exactly the state the step describes, so you can jump in anywhere.

> **About the numbers.** The explorer computes every number it shows, live, from the
> trained model. This guide quotes some of them so you can check that you are looking
> at the right thing. If a number on your screen differs from the one here, trust the
> screen.

---

## Before you start: the screen and the streams

Open the explorer: <https://dkirkby.github.io/attention/#act1/audio/e1>

The **top bar** has the three Act tabs, a link back to this walkthrough, and a
light/dark theme toggle. Below it, the **domain strip** has three controls:

- the domain buttons (**Audio**, **Image**, **Text**);
- the example stepper (‹ Example 1 of 8 ›);
- a one-line summary of the stream: how many tokens it has, the embedding size $d$,
  and which token is the *target*.

The domain, the example, the target and the selected token stay the same when you switch
tabs.
At the bottom of each Act, a **Next** button leads on to the following Act.
The page address (the part after `#`) records them, so you can bookmark or share any
view.

### Three streams, one job

Each domain is a sequence of **tokens**. One token is the **target**, and the task is
to classify it. The target alone is never enough to decide. Something elsewhere in
the sequence settles it.

| Domain | Tokens | The target | What settles it |
|---|---|---|---|
| **Audio: Echoes** | 16 frames of sound, 0.2 s each | a faint echo: which instrument made it? | The echo keeps its note's pitch but loses its timbre. The original note, earlier in the clip, still has the timbre. |
| **Image: Sky image** | a 4×4 grid of patches of a sky field | a faint compact source: star or galaxy? | The *seeing* (the blur from the atmosphere) is shared across the image. It can be measured only on a bright star somewhere else in the field. |
| **Text** | a 12-word sentence | an ambiguous word (*pitch*, *range*, *scale*, *bar*, *record*, *ring*): music, sport, nature or money? | Cue words elsewhere in the sentence, sometimes just one, belong to the intended sense alone. |

**Try it.** In Audio, press **▶ Play clip**, then click frame 12 and press **▶ Play
selected frame**. Then click frame 2 and play it. Frame 12 is a faint echo of frame 2's
C4. It has the same pitch, but it sounds thinner because its overtones are gone.

The echo comes ten frames (two seconds) after its note, as if from a distant wall. The A#4
in frame 1 echoes ten frames later too, in frame 11. Every echo in a clip has the same
delay, and other clips have other delays. The last three notes come too late for their
echoes to fit in this clip.

**Changing the target.** Clicking a token *selects* it, so you can inspect it. The target stays
where it is, marked with a dashed box. Some examples have another token the models could be asked
about: a frame that holds one echo and nothing else, or a second ambiguous word. Select one and
press **Make this the target** under the embedding bars. Here frame 11 is such a token:
<https://dkirkby.github.io/attention/#act1/audio/e1/target11>. Now the
question is which instrument played the A#4 in frame 1. The line under the button says which tokens
can be the target. A sky image has only one.

### Tokens become vectors

Under the token view, the arrow "↓ each token becomes a vector" points to the
**embedding bars** $X_1 \dots X_n$. Each column holds one token's $d$ numbers ($d = 8$
for audio and image, $d = 16$ for text). From here on, attention sees only these
vectors. This is why the same machinery works on sound, pixels and words.

How a sound, a patch of sky or a word becomes a vector is a story of its own. The
[Tokens Explorer](https://dkirkby.github.io/tokens/) tells it, and comes before this one.
Its text story ends with a puzzle: the word *ring* has a single vector, whatever the
sentence around it. This explorer picks up there.

The embeddings carry **content only**: what is in the token, not where it is. Keep
that in mind. It comes back at the very end.

---

## Act 1: why attention?

**The question:** the target cannot decide alone, so which other tokens should it
read, and how much of each?

Act 1 compares four ways of gathering context. All four use the same tokens. Each was
trained separately to do its best on the same task. They differ only in the
**weights** $\alpha$ that say how much each token contributes to the target's
context:

$$z_t = \sum_j \alpha_{tj} v_j$$

Then a small classifier reads the target's own vector together with $z_t$.

### Step 1: alone

Open <https://dkirkby.github.io/attention/#act1/audio/e1>

The **context simulator** in the middle has four cards. **Alone** is selected. Each
card shows:

- the mode's prediction for this example (✓ or ✗);
- its accuracy on held-out test examples;
- a meter with a tick at chance level (25% for four instruments).

Look at the **Alone** card. Its test accuracy is about chance. The echo really does
not know where it came from: a C4 echo sounds the same whichever instrument played
the C4.

### Step 2: uniform average

Click **Uniform average**: <https://dkirkby.github.io/attention/#act1/audio/e1/uniform>

Faint arcs now link every frame to the target with equal weight, $1/16$. The prediction is
still wrong (brass). The clip holds three brass notes and only one clarinet note, so
an average of every note's timbre points the wrong way.

> **Ask yourself:** the uniform average does let the right note in. Why isn't that
> enough?

<details><summary>Answer</summary>

The deciding note gets the same 1/16 share as every silent frame and every other
note. Its signal is diluted by the tokens that don't matter.
</details>

### Step 3: local window

Click **Local window**: <https://dkirkby.github.io/attention/#act1/audio/e1/local>

This mode learns a weighting of the target and its neighbours, ±2 frames. It works
like a convolution, the usual local alternative. The arcs reach frames 10 to 14. The
source, C4 in frame 2, is ten frames back, far outside the window, so the prediction is
wrong again.

### Step 4: attention

Click **Attention**: <https://dkirkby.github.io/attention/#act1/audio/e1/attention>

The arcs now pick out frame 2, and the prediction is **clarinet**, correct and confident.
In the **Prediction** panel on the right:

- **weights onto the target** lists the top tokens. Frame 2 (clarinet C4) gets about 44%,
  and the echo itself gets most of the rest;
- the line tagged **decides** says the deciding frame gets about 83% of the weight that
  does not land on the target itself;
- the **class probabilities** show what the classifier makes of that context.

> **Ask yourself:** why does the echo give so much weight to *itself*?

<details><summary>Answer</summary>

Attention weighs tokens by how well they match the target, and an echo has the same
pitch as itself. In this domain that does no harm: the echo's own vector adds no
timbre, so the classifier relies on the source for that.
</details>

> **Ask yourself:** every echo in this clip comes ten frames after its note. Couldn't a
> model just look ten frames back?

<details><summary>Answer</summary>

In this clip, yes. But the delay is different in other clips, anywhere from 3 to 10 frames, so
no fixed offset works for all of them. Nor can this model work out the delay of each clip:
its vectors say what is in a frame, not which frame it is. It finds the source by its pitch
instead.
</details>

Now compare the four **test accuracies** on the cards. One example is an anecdote.
The test accuracies are the evidence: attention is near 100%, and every other mode is
far below.

### Step 5: the same story in text and in the sky

**Text, example 2:** <https://dkirkby.github.io/attention/#act1/text/e2/attention>

> the gymnast saw the jeweler with a diamond ring near the bar

The target is *bar* (word 12), and the cue is *gymnast* (word 2), so the sense is sport.
Step through the four cards:

- **Uniform** says *nature*. *Gymnast* is only one word in twelve, and the average
  drowns it.
- **Local** says *nature* too. *Gymnast* is ten words back, far outside its window.
- **Attention** puts about 96% of its weight on *gymnast*.

**The same sentence, another target.** Now click *ring* (word 9) and press **Make this the
target**: <https://dkirkby.github.io/attention/#act1/text/e2/target9/attention>. The words and
their vectors are the same, but now the question is about *ring*. Its weight goes to *diamond* and *jeweler*, about half each,
and the sense is money. One sentence, two targets, two different sets of weights: each
word asks its own question. (Example 4 opens on this same pair.)

**The same word, another sentence.** In example 3 the target is *bar* again:
<https://dkirkby.github.io/attention/#act1/text/e3/attention>. Its vector $X$ is the same as in
example 2, number for number. This time the weight goes to *lagoon*, *sand* and *tide*,
and the sense is nature. Now click **Local window**. It is wrong, even though *sand* is
right beside *bar*. The window's weights are fixed per offset, so it cannot know *which*
neighbour is the cue in this sentence.

Examples 5 and 6 make the same point with *pitch*. Both sentences end "and then there
was a small pitch", and only the second word says which kind.

That is the key idea of Act 1. Attention chooses its weights from the **content** of
the tokens, separately for every input. The other modes use weights fixed in advance.

**Image, example 4:** <https://dkirkby.github.io/attention/#act1/image/e4/attention>

The target is patch #8. The one bright star is patch #5, on the same row but not
next to it. The local window (the 3×3 patches around the target) misses the star and
gets the answer wrong. Alone and uniform get it right, but only just (near 50%).
Attention finds the star and is confident. Compare the test accuracies on the cards:
in this domain uniform does better than in the others, but attention is still about
20 points ahead.

Look at patch #8 and decide for yourself: star or galaxy? Then press **Perfect seeing,
with labels** under the image. It shows the same objects with no noise and almost no
blur, and names them. Patch #5 is a point, and patch #8 is a little wider, so it is a
galaxy. In the real image the air has blurred both to about the same size. That is why the
target needs a bright star: the star shows how wide a point looks through this air. The
model never sees the sharp view, and the switch goes off at each new example, because it
gives away the answer.

**Where the sentences come from.** Examples 1 to 7 were written for this page. The
models were trained and tested on random sentences made from the same words, and
example 8 is one of those: <https://dkirkby.github.io/attention/#act1/text/e8>. It reads like
word salad, and that does no harm: the model sees a bag of words, and its embeddings say
nothing about order (see the end of Act 3). The random sentences are also harder. Each one
holds several ambiguous words, and each of those has its own cue. The test accuracies
on the cards are for random sentences.

### Step 6: honest exceptions

Attention is not magic, and the explorer says so when an example goes against the
rule:

- **Text, example 8:** <https://dkirkby.github.io/attention/#act1/text/e8/attention>.
  The cue (*champion*, word 12) gets only about 3% of the weight, although the prediction
  is right. We chose this random sentence because attention misses its cue. The panel
  flags it as "one of the exceptions". The panel's last line gives the measured rate for each class: the
  deciding tokens get most of the weight in roughly 91–94% of test examples.
- **Image, example 7:** <https://dkirkby.github.io/attention/#act1/image/e7/attention>.
  Attention does find both stars. Nearly all the weight that leaves the target lands
  on them. The prediction is still wrong (galaxy, when it is a star), and the panel
  says so: finding the right tokens is necessary, but the information in them still
  has to be read correctly. **Perfect seeing, with labels** shows that the target really
  is a point.

### What Act 1 established

| Mode | Weights $\alpha$ | Fails when |
|---|---|---|
| Alone | all on the target | the answer is anywhere else |
| Uniform | $1/n$ each | the deciding token is diluted by the rest |
| Local window | learned, fixed per offset | the deciding token is far away, or the window can't tell which neighbour matters |
| **Attention** | **computed from the content of each input** | rarely; the explorer shows the exceptions |

**The bridge to Act 2:** attention's weights are *computed*. Act 2 shows how.

---

## Act 2: the math

**The question:** how does the target decide which tokens matter? Follow one query
through the formula.

Open <https://dkirkby.github.io/attention/#act2/text/e2>

The token stream now sits beside the **equation banner**:

$$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Below the equation are five labelled chips:

- **Query** $Q$: what the target looks for;
- **Key** $K$: what each token offers to be matched by;
- **Scale** $\sqrt{d_k}$: keeps the scores in range;
- **Normalize** (softmax): weights that sum to 1;
- **Value** $V$: what each token passes on.

The four cards underneath compute those steps in order: **1. Match**, **2. Scale**,
**3. Normalize**, **4. Mix**.

**Try it.** Hover over a term in the equation. Its card lights up. Hover over a card
and its terms light up. The colours stay the same everywhere: Q is red, K teal, V
amber, and the weights α violet.

Act 2 always follows **the target's query**, because the prediction is the target's.
Clicking a token selects a **key** to inspect.

### Step 1: Match, $q \cdot k$

Each token has a query and a key, both 2-D vectors here ($d_k = 2$). Because they are
2-D, the **compass** shows them exactly, with no projection. The red arrow is the
target's query, $q_{12}$ (*bar*). The teal arrows are the keys of all 12 words.

The **score** of a key is its dot product with the query:

$$q \cdot k = |q| |k| \cos\theta$$

A key that points the same way as the query, and is long, scores high. A key at right
angles scores zero, and one pointing away scores negative. The dashed line drops the
selected key onto the query's direction. That shadow, times $|q|$, is the score.

**Try it.** Click a few keys on the compass, or click words in the token stream. The
sentence under the compass gives each key's numbers. Then open the key of *gymnast*:
<https://dkirkby.github.io/attention/#act2/text/e2/t2>. It has the top score of all
the keys.

The heatmap below is the whole **score matrix** $S = QK^\top$: every query against
every key. Blue scores are positive and brown ones negative. Act 2 uses one row of it, the target's, which is outlined. The selected
key's column is dashed.

> **Ask yourself:** the query and the keys are computed from the same embeddings.
> What makes the query of *bar* line up with the key of *gymnast* and not with
> *diamond*?

<details><summary>Answer</summary>

The matrices $W_Q$ and $W_K$, which were learned. They map the embeddings into a
space where a word's query points toward the keys of its own cue words. Act 3 is
about these matrices.
</details>

### Step 2: Scale, $\div\sqrt{d_k}$

The top of the card reports what dividing by $\sqrt{2} \approx 1.41$ does in the
trained model. *Gymnast*'s weight is about 96% with the scale and 99% without it.
At $d_k = 2$ the scale is a small correction.

Below that is a **stress test** on random vectors, *not* the trained model. It shows
why the scale is in the formula. It draws one random query and 12 random keys with
$d_k$ components, 64 times for each setting.

**Try it.**

1. Leave "Divide the scores by √dₖ" checked, and slide $d_k$ from 2 to 512. The
   median top weight stays about the same (between 0.24 and 0.27).
2. Uncheck the box and slide again. The top weight climbs toward 1, and the entropy
   falls toward 0 bits. The softmax puts all its weight on one key.

A dot product of $d_k$ random components grows like $\sqrt{d_k}$, so dividing by
$\sqrt{d_k}$ keeps the scores on the same scale at any size. Without the scale, a
large model's softmax saturates. Its gradient then vanishes, and training stalls.

### Step 3: Normalize, softmax

The scaled scores go into the softmax:

$$\alpha_j = \frac{e^{s_j}}{\sum_i e^{s_i}}$$

The bars show the resulting weights. They are all positive and **sum to 1**, as the
line under the bars confirms. These are the same weights drawn as arcs in the token
stream, and they are what Act 1 called attention's $\alpha$.

**Try it: drag a score.** With *gymnast* selected
(<https://dkirkby.github.io/attention/#act2/text/e2/t2>), drag the slider under the
bars to the left. As *gymnast*'s score falls, its weight shrinks, and the softmax hands
the weight to the other words. Watch the **Mix** card: the prediction flips away from
sport. Press **Reset**.

Now select *diamond* (<https://dkirkby.github.io/attention/#act2/text/e2/t8>) and
drag its score to the right. The *bar* becomes a bar of gold: the sense is money. One score controls where the
context comes from. That is exactly the lever $W_Q$ and $W_K$ learn to set.

### Step 4: Mix, $\times V$

Each token's **value** $v_j$ is a 2-D point in the plane ($d_v = 2$). The output is
their weighted sum:

$$z_{12} = \sum_j \alpha_{12,j} v_j$$

Because the weights are positive and sum to 1, $z$ is the **centre of mass** of the
value dots, each weighted by its α. The sentence below the plane writes out the
largest terms. The **prediction** panel shows what the classifier reads from $z$
together with the target's own vector.

Notice the division of labour. **Keys decide who gets weight. Values decide what
they pass on.** A token can be easy to find (a strong key) and carry the answer (an
informative value), and the two jobs use different matrices.

### Step 5: break the math

Each "Break the math" toggle removes one piece of the formula and recomputes every
card and the prediction. The banner strikes out the missing term. Use the echo
example, where the effects are clear:
<https://dkirkby.github.io/attention/#act2/audio/e1>

| Toggle | What to look for | In this example |
|---|---|---|
| **Remove the softmax** | The weights can be negative (hatched bars, hollow dots) and no longer sum to 1, so $z$ is not an average and can land far outside the values. | The prediction flips to flute. |
| **Remove ÷√dₖ** | The weights get a little sharper. | No change in the prediction: at $d_k = 2$ the scale barely matters, as the stress test predicted. |
| **Use K in place of V** | The target blends what each token offers to be *matched by*, not what it *carries*. | The prediction flips to organ. |

> **Ask yourself:** why does swapping K for V break things? Both come from the same
> tokens.

<details><summary>Answer</summary>

$W_K$ was trained to make tokens *findable* by the right query. $W_V$ was trained to
carry the information the classifier needs, here timbre. The key of a clarinet note says
"I am a C4", which is what the echo matched on. It doesn't say "I am a clarinet".
</details>

### What Act 2 established

$$\underbrace{q_t\cdot k_j}_{\text{match}} \xrightarrow{\div\sqrt{d_k}} \text{scores} \xrightarrow{\text{softmax}} \underbrace{\alpha_{tj}}_{\text{Act 1's weights}} \xrightarrow{\sum_j \alpha_{tj} v_j} z_t \to \text{prediction}$$

**The bridge to Act 3:** every arrow above is fixed arithmetic. The only things that
could have been learned are where $q$, $k$ and $v$ come from.

---

## Act 3: what is learned?

**The question:** only three small matrices are stored. Everything else is computed
fresh for each input.

Open <https://dkirkby.github.io/attention/#act3/audio/e1>

Three panels sit beside the token stream:

- **Parameters** holds the three matrices $W_Q$, $W_K$, $W_V$ as editable grids. For
  audio they are $8 \times 2$: 48 numbers in all, or 96 for text. The
  **provenance** line says where the current weights came from ("Pre-trained").
- **Transformation** shows $Q = XW_Q$, $K = XW_K$, $V = XW_V$ as heatmaps. Below them
  is the Q/K plane: small red dots are every token's query, the arrow is the target's,
  and the teal dots are the keys, sized by their weight onto the target. Then comes
  the target's prediction.
- **Proof** holds two experiments, **Next example** and **Shuffle tokens**.

In the Act 3 heatmaps, hatched cells are negative.

### Step 1: from embeddings to Q, K, V

Look at the shapes in **Transformation**. $X$ is $16 \times 8$, one row per frame. Each
matrix turns a row of 8 numbers into 2. Every token goes through the **same**
matrices, so the query of frame 5 and the query of frame 12 differ only because their
embeddings differ.

### Step 2: edit a weight

Click a cell of $W_Q$. Press ↑ or ↓ to nudge it by 0.1 (with Shift, by 1), or drag
the slider under the grids. Watch three things:

- the $Q$ heatmap changes, one column for every row at once;
- in the plane, the target's query arrow swings, and the key dots grow or shrink as
  their weights change;
- the provenance reads "Modified from Pre-trained (1 edit)".

Press **Restore** to go back.

### Step 3: turn attention into an average

Each grid has two buttons above it: **×0** and **×2** multiply every cell of that
matrix at once, and each counts as one edit.

For this step, use example 4, whose target is a flute's echo:
<https://dkirkby.github.io/attention/#act3/audio/e4>

Press **×0** under $W_Q$. Every query is now the zero vector, so every score is 0, and
the softmax gives each frame exactly $1/16$. The arcs in the token stream and the
violet α bars in the Proof panel all become equal, and the line under the prediction
says so. **Attention with $W_Q = 0$ is Act 1's uniform average**, and the prediction
collapses to brass.

Now pick $\eta = 0.1$ and press **Step** two or three times. The batch loss is
measured on 256 training examples. It falls from about 5.1 to 0.2 after one step, then
to about 0.1. The gradient tells $W_Q$ which way to point the queries, and after one
step the prediction is flute, as it should be.

Now press **Load pre-trained**, then **×2** under $W_Q$. Every score doubles, so the
softmax gets sharper: the top weight rises, as it did in Act 2 when you removed
$\div\sqrt{d_k}$. Press **Restore** when you are done.

### Step 4: start from random weights and take one step

Press **Load random (seed 12345)**. The prediction is now usually wrong, and the
batch loss is far *above* chance (about 7.3, where chance is $\ln 4 \approx 1.39$).
The classifier was trained to read the pre-trained values. Fed meaningless ones, it
is confidently wrong.

Choose a learning rate $\eta$ and press **Step**. Each press is one full gradient step
on $W_Q, W_K, W_V$, with the classifier held fixed:

$$W \leftarrow W - \eta \nabla_W L$$

The panel shows the batch loss before and after. Try this:

1. At $\eta = 0.03$, step a few times. The loss falls slowly.
2. At $\eta = 0.3$, keep stepping. The loss falls for a few steps, then climbs, and the
   panel says "up: η is too large here". You have overshot the minimum.

This is one gradient step at a time, on purpose: there is no training loop here. A
few steps lower the loss, but they won't rebuild the pre-trained model. That took
about 3,750 steps of a different optimizer (Adam), with the classifier trained at the
same time.

### Step 5: the proof, part 1: Next example

Press **Load pre-trained**. Then press **Next example →** in the Proof panel a few
times. Each time:

- the lock line says the 48 numbers in $W_Q, W_K, W_V$ are **unchanged by the new
  example**;
- the target's row of α (the violet bars) is entirely different, and for this example
  α is $16 \times 16 = 256$ numbers;
- $X$, $Q$, $K$ and $V$ all change in Transformation.

This is the central distinction of Act 3:

| | Learned once, stored | Computed fresh for every input |
|---|---|---|
| **What** | $W_Q, W_K, W_V$ (parameters) | $Q, K, V$, the scores $S$, the weights $\alpha$, the output $z$ (activations) |
| **Size here** | 48 numbers, or 96 for text | grows with the input: $n \times n$ weights |

Now switch domain to **Text**, then back to **Audio**. Each domain keeps its **own**
weights, as the line under the α bars confirms. The formula is shared across audio,
image and text. The weights are not, because each was trained for its own task.

> Acts 1 and 2 always show the pre-trained model. Your edits in Act 3 don't change
> them.

### Step 6: the proof, part 2: Shuffle tokens

Press **Shuffle tokens**. The tokens are put in a new order and attention runs again.
The chart shows the target's weights before and after shuffling, each bar labelled
with its original position. Every weight moved with its token. The largest mismatch is
exactly 0, or about $10^{-16}$ from rounding. The prediction is unchanged.

**Attention alone does not know the order of its tokens.** In mathematical terms it is
*permutation equivariant*: shuffle the inputs and the outputs shuffle the same way.
That is fine for the three tasks here, because each can be solved without it. Music,
images and sentences generally *do* depend on order, though, and that is the job of
**position encodings**, the next topic.

### What Act 3 established

- Training adjusts three small matrices. Everything else is fixed arithmetic,
  recomputed for each input.
- $W_Q$ and $W_K$ decide *who looks at whom*. $W_V$ decides *what gets passed on*.
- The same formula serves audio, an image and text. Only the learned weights differ.
- Attention by itself is blind to order.

---

## Putting it together

```mermaid
flowchart LR
  X["tokens → embeddings X<br/>(content only)"] -->|"× W_Q"| Q[Q]
  X -->|"× W_K"| K[K]
  X -->|"× W_V"| V[V]
  Q --> S["scores q·k"]
  K --> S
  S -->|"÷√dₖ, softmax"| A["weights α<br/>(Act 1's arcs)"]
  A --> Z["z = Σ α v"]
  V --> Z
  Z --> P[prediction]
```

| Concept | Where you saw it |
|---|---|
| A token alone is ambiguous | Act 1, the Alone card |
| Averaging dilutes, windows miss | Act 1, Uniform and Local cards |
| Weights from content, per input | Act 1, Attention; Act 2, drag a score |
| Dot product = alignment × length | Act 2, Match compass |
| Why divide by √dₖ | Act 2, stress test |
| Softmax makes a weighted average | Act 2, Normalize; Remove the softmax |
| Keys to find, values to carry | Act 2, Use K in place of V |
| Parameters vs activations | Act 3, Next example |
| Uniform average is attention with q = 0 | Act 3, Step 3 |
| One gradient step; learning rate too large | Act 3, Step and the η stops |
| Attention ignores order | Act 3, Shuffle tokens |

### Questions to take away

1. In Act 1, the local window failed on text example 3 even though the cue was inside
   its reach. What would a window need, to succeed there? Is that still a window?
2. The stress test used random vectors. Why would a *trained* model with large $d_k$
   face the same problem at the start of training?
3. Press **×0** under $W_K$ instead of $W_Q$ (Act 3, Step 3). Predict what happens,
   then check. What about **×0** under $W_V$?
4. Shuffle tokens left the prediction unchanged. Name a task, in any of the three
   domains, where that would be a serious flaw.

### Not covered here

The explorer shows a single attention head, with no position information, classifying
one target token. Multi-head attention, position encodings, masking and the
transformer block come next in the course.
