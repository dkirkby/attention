# Implementation Plan: Attention Unlocked (Interactive Explorable Explanation)

## 1. Background & Project Objectives

**Attention Unlocked** is an interactive, client-side web application designed as an explorable explanation of the self-attention mechanism. Unlike traditional tutorials that rely exclusively on Natural Language Processing (NLP), this application makes **modality-independence** its core structural mechanic—demonstrating that once any data stream is tokenized and embedded into vectors $X \in \mathbb{R}^{n \times d}$, attention operates identically across domains.

### Learning Objectives
By the end of the interactive experience, a learner must be able to explain:
1. **What problem attention solves:** Why isolated tokens are ambiguous, why fixed locality/uniform averaging drowns out signal, and how dynamic, content-based routing solves long-range context gathering.
2. **How attention is formulated mathematically:** The role of every term in $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$.
3. **What the learnable parameters are:** The distinction between *static learned parameters* ($W_Q, W_K, W_V$ stored on disk) and *dynamic activations* ($Q, K, V$, and attention weights $\alpha$ recomputed per input).

### Visual References
Design and layout targets are defined by the provided UI mockups:
* `screenshot1.jpeg` — **Act 1:** Persistent header, Domain-Agnostic Token Stream Selector, Token Grid, Context Blindness Simulator, and Live Classifier output.
* `screenshot2.jpeg` — **Act 2:** Interactive color-coded equation banner and 4-stage horizontal mathematical pipeline ($QK^T$, $\div \sqrt{d_k}$, $\text{softmax}$, $\times V$).
* `screenshot3.jpeg` — **Act 3:** Editable $W_Q, W_K, W_V$ weight matrices, SGD training loop with loss curve, $X \cdot W \to Q, K, V$ transformation view, 2D latent projection plot, and Input Swap Proof panel.

---

## 2. Technical Architecture & Design System

### Recommended Tech Stack
* **Framework:** React 18+ with TypeScript and Vite (fast builds, strict typing for matrix dimensions).
* **Styling:** Tailwind CSS (dark-mode-first palette matching `screenshot1/2/3.jpeg`).
* **Math Rendering:** KaTeX (for crisp, fast LaTeX rendering with custom span hooks for bidirectional hover-linking).
* **Visualization:** Custom inline SVG / HTML5 Canvas for 2D vector compasses, attention arcs, and loss curves (avoids heavy charting library overhead and guarantees 60 FPS interactivity).
* **Testing:** Vitest (unit/math tests), React Testing Library (component tests), and Playwright (E2E & visual regression).

### Strict Semantic Color System
Maintain identical color mappings across prose, equations, matrices, and charts:
* **Input Tokens ($X$):** Neutral Slate (`#64748B` / `#94A3B8`)
* **Queries ($Q, W_Q$):** Coral / Orange (`#F97316` / `#EF4444`)
* **Keys ($K, W_K$):** Teal / Cyan (`#14B8A6` / `#10B981`)
* **Values ($V, W_V$):** Amber / Gold (`#F59E0B` / `#EAB308`)
* **Attention Weights ($\alpha$) & Softmax:** Deep Indigo / Violet (`#6366F1` / `#8B5CF6`)

### Core Directory Structure
```text
src/
├── engine/
│   ├── math.ts            # Pure linear algebra: matmul, transpose, softmax, dot, scale
│   ├── attention.ts       # Forward pass & intermediate activation snapshots
│   ├── trainer.ts         # Client-side SGD loop for Act 3 (computes gradients for W_Q, W_K, W_V)
│   └── prng.ts            # Seeded PRNG for deterministic initializations & tests
├── data/
│   ├── domains.ts         # Unified TokenStream interface
│   ├── imagePatches.ts    # 4x4 grid (Dog Catching Frisbee + alternate scene)
│   ├── audioMusic.ts      # Note/spectrogram tokens (tension/resolution + alternate song)
│   ├── sensorTelemetry.ts # Smart building time-series (temp drop + HVAC/window)
│   ├── textAnchor.ts      # Short ambiguous sentence ("The crane lifted...")
│   └── unseenDomain.ts    # 5th domain (e.g., Chess board) for Knowledge Check
├── components/
│   ├── layout/            # TopNav, DomainSwitcher, VectorCollapseTransition
│   ├── act1/              # TokenStreamView, ContextBlindnessSimulator, ClassifierOutput
│   ├── act2/              # InteractiveEquation, MatchCompass, ScaleStressTest, SoftmaxBudget, ValueMixer
│   ├── act3/              # WeightMatrixEditor, TransformationFlow, LatentSpace2D, InputSwapProof
│   └── knowledgeCheck/    # BreakTheMathDebugger, StaticDynamicSorter, SynthesisCard
└── App.tsx
```

---

## 3. Phased Implementation Plan

Each phase is designed as a self-contained milestone for an LLM coding agent. **Do not proceed to the next phase until all acceptance criteria and tests for the current phase pass.**

### Phase 1: Core Math Engine, Seeded Data & App Shell
**Goal:** Build the deterministic math/ML engine, define all four tokenized domain datasets, and scaffold the persistent navigation shell.

* **Tasks:**
  1. Initialize Vite + React + TypeScript + Tailwind CSS + Vitest project.
  2. Implement `src/engine/math.ts` with pure functions: `matmul`, `transpose`, `dotProduct`, `scaleMatrix`, `softmaxRows`, and `cosineSimilarity`.
  3. Implement `src/engine/attention.ts` returning a full `AttentionTrace` object containing $Q$, $K$, $V$, raw scores $S = QK^T$, scaled scores $S_{\text{scaled}}$, attention weights $\alpha$, and output $Z = \alpha V$.
  4. Define a unified `TokenStream` schema in `src/data/domains.ts` (each token has `id`, `label`, `visualPayload`, `embedding: number[]`, `isAmbiguousTarget?: boolean`, and `groundTruthLabel`).
  5. Populate the 4 primary domains (`imagePatches`, `audioMusic`, `sensorTelemetry`, `textAnchor`) with curated toy embeddings ($n \in [6, 16]$, $d = 4$) engineered so that the target token genuinely resolves when attending to its key context tokens.
  6. Build the persistent top navigation bar (`Act 1 -> Act 2 -> Act 3 -> Knowledge Check`) and the pinned **Domain-Agnostic Token Stream Selector** (matching the top chrome in `screenshot1.jpeg`).
  7. Implement the **Vector Collapse Animation**: switching domains briefly animates raw tokens collapsing into uniform vertical embedding bars ($X_1 \dots X_n$).

* **Verification & Tests:**
  * Unit tests verify matrix shapes, `softmaxRows` summing to $1.0 \pm 10^{-6}$, and numerical stability for large logits.
  * Unit tests verify every domain dataset loads cleanly and produces valid non-NaN `AttentionTrace` outputs.

---

### Phase 2: Act 1 — The Problem Attention Solves
**Reference:** `screenshot1.jpeg`
**Goal:** Visually demonstrate why isolated tokens and uniform averaging fail, and how dynamic attention routing resolves ambiguity.

* **Tasks:**
  1. **Left Panel (`TokenStreamView`):** Render the active domain's tokens (e.g., $4 \times 4$ image grid with patch indices `#1`–`#16`, piano roll notes, sensor timeline, or text chips) plus the horizontal row of embedding bars ($X_1 \dots X_n$) underneath. Allow clicking any token to inspect it, defaulting to the ambiguous target token (e.g., Patch `#11`).
  2. **Center Panel (`ContextBlindnessSimulator`):** Implement 3 selectable radio cards:
     * *Isolated (No Context):* Uses only the target token's raw vector.
     * *Uniform Average (Fixed Pooling):* Averages all tokens equally ($\alpha_j = 1/n$).
     * *Dynamic Attention Routing:* Uses computed attention weights $\alpha$. Overlay curved weighted arcs on the left-panel token stream when active.
  3. **Right Panel (`ClassifierOutput`):** Render a live bar chart showing the top contributing tokens' weights and a simulated classifier readout (e.g., `"Unknown Blur (52%)"` $\to$ `"Generic Outdoors (41%)"` $\to$ `"Flying Disc / Frisbee (96%)"`), plus the Learning Takeaway callout.

* **Verification & Tests:**
  * Component test: Switching between the 3 simulator modes updates the classifier confidence and top-token bar chart deterministically.
  * Component test: Switching the top Domain Selector updates all 3 panels in Act 1 without runtime errors or stale token indices.

---

### Phase 3: Act 2 — The Mathematical Formulation ($Q, K, V$ Pipeline)
**Reference:** `screenshot2.jpeg`
**Goal:** Make $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ interactive and geometrically intuitive.

* **Tasks:**
  1. **Top Banner (`InteractiveEquation`):** Render the color-coded equation with sub-labels (*Query*, *Key*, *Scale*, *Normalize*, *Value*). Implement **bidirectional hover-linking**: hovering a term in the equation highlights the corresponding pipeline card below, and hovering a pipeline card highlights its term in the equation.
  2. **Stage 1 (`MatchCompass` — $Q \cdot K^T$):** Render a 2D SVG vector compass showing the selected token's Query vector $Q_i$ alongside Key vectors $K_j$ for other tokens, plus a mini dot-product matrix heatmap. Clicking/hovering a Key highlights the angle and dot-product score.
  3. **Stage 2 (`ScaleStressTest` — $\div \sqrt{d_k}$):** Add a slider for dimension $d_k \in [2, 512]$ and a toggle checkbox for `Scale Enabled`. Render a live SVG curve showing softmax saturation/gradient flatlining when scaling is disabled at high $d_k$.
  4. **Stage 3 (`SoftmaxBudget` — $\text{softmax}$):** Display interactive probability bars summing to $100\%$ ($\sum \alpha_i = 1.00$). Allow users to drag a single raw logit score up/down and watch all other bars dynamically redistribute to preserve the budget.
  5. **Stage 4 (`ValueMixer` — $\times V$):** Display each token's Value vector as a colored bar swatch and show the resulting weighted sum $Z_i = \sum \alpha_{ij} V_j$ as a live blended output bar.

* **Verification & Tests:**
  * Unit test: Verify that disabling scaling at $d_k = 512$ produces near-one-hot softmax outputs (max weight $> 0.99$) while enabling scaling keeps entropy high.
  * Component test: Dragging a raw score in Stage 3 updates Stage 4's blended output vector $Z_i$ in real time while maintaining $\sum \alpha_i = 1.00$.

---

### Phase 4: Act 3 — What Actually Gets Learned? ($W_Q, W_K, W_V$ Playground)
**Reference:** `screenshot3.jpeg`
**Goal:** Eliminate the misconception that attention weights are stored, by letting users manually sculpt and train $W_Q, W_K, W_V$ via gradient descent.

* **Tasks:**
  1. **Client-Side Trainer (`src/engine/trainer.ts`):** Implement a lightweight, deterministic numerical or analytical gradient descent step (SGD) that updates compact $4 \times 2$ matrices $W_Q, W_K, W_V$ to minimize MSE/cross-entropy against a target attention pattern for two preset objectives per domain (e.g., *"Detect Action & Interaction"* vs. *"Group by Color/Texture"*).
  2. **Left Panel (`WeightMatrixEditor`):** Render interactive heatmapped grids for $W_Q$, $W_K$, and $W_V$ with sliders/draggable cells. Include the Preset Training Objective dropdown, a **"Train 50 Steps (SGD)"** button that animates 50 steps at 60 FPS, and a live SVG Loss Curve.
  3. **Center Panel (`TransformationFlow` & `LatentSpace2D`):** Show $X \times W_Q \to Q$, $X \times W_K \to K$, $X \times W_V \to V$ matrices updating live, above a 2D scatter/vector plot where Query and Key points physically rotate and cluster as weights change.
  4. **Right Panel (`InputSwapProof`):** Add **"Swap Input: Load New Scene"** and **"Swap Domain"** buttons. Trigger a brief animation displaying a gold padlock icon over $W_Q, W_K, W_V$ (`LOCKED / UNCHANGED`) while pulsing the attention weights $\alpha$ (`DYNAMICALLY COMPUTED FOR NEW STREAM`).

* **Verification & Tests:**
  * Unit test (`trainer.ts`): Running 50 SGD steps strictly reduces loss ($L_{50} < L_0$) and modifies $W_Q, W_K$ without mutating input $X$.
  * Component test: Clicking "Swap Input" changes $X$, $Q$, $K$, $V$, and $\alpha$ while asserting deep equality on $W_Q, W_K, W_V$ before and after the swap.

---

### Phase 5: Knowledge Check & Polish
**Goal:** Verify user mastery of all three learning objectives and ensure production-grade UX.

* **Tasks:**
  1. **Break-the-Math Debugger:** Load the unseen 5th domain (`unseenDomain.ts`, e.g., Chess board tokens). Inject a selectable/randomized bug (missing `softmax`, missing $\sqrt{d_k}$, or $V$ replaced by $K$). Let the user inspect the broken output and diagnose the fault with immediate explanatory feedback.
  2. **Static vs. Dynamic Sorter:** Interactive drag-or-click tagging exercise where users classify $W_Q, W_K, W_V, Q, K, V, \alpha, X$ as either *Learned Parameter (Saved on Disk)* or *Computed Activation (Changes per Input)*.
  3. **One-Sentence Synthesis Card:** Structured fill-in-the-blank prompt with a "Compare with Reference Answer" toggle.
  4. **Accessibility & Responsive Audit:** Keyboard navigation for all sliders/tabs, ARIA labels for SVG diagrams, and responsive stacking on tablet/narrow viewports.

* **Verification & Tests:**
  * Component tests for all 3 Knowledge Check widgets (correct/incorrect state handling and feedback rendering).

---

## 4. End-to-End & Visual Testing Plan

Run the following Playwright test suite before marking the project complete:

1. **Full User Journey E2E (`e2e/journey.spec.ts`):**
   * Load app $\to$ switch through all 4 domains in the top selector $\to$ toggle all 3 modes in Act 1 $\to$ navigate to Act 2, toggle $\sqrt{d_k}$ scaling, adjust $d_k$ slider $\to$ navigate to Act 3, click "Train 50 Steps (SGD)", verify loss decreases, click "Swap Input", verify weights remain locked $\to$ complete Knowledge Check.
2. **Visual Regression Check:**
   * Capture full-page screenshots of Act 1, Act 2, and Act 3 at `1440x900` desktop resolution and compare layout hierarchy, semantic colors, and typography against `screenshot1.jpeg`, `screenshot2.jpeg`, and `screenshot3.jpeg`.
3. **Zero-Console-Error Gate:**
   * Assert zero uncaught exceptions, React hydration/key warnings, or `NaN` strings rendered anywhere in the DOM across all domain/act combinations.

---

## 5. Instructions for the Coding Agent

* **Keep Math Pure:** Never embed matrix math inside React components. All calculations belong in `src/engine/` with 100% unit test coverage.
* **No Backend Dependencies:** Everything—including image patch rendering (use clean SVG/Canvas illustrations or bundled local assets), audio synthesis (optional Web Audio API tone preview), and SGD training—must run 100% client-side.
* **Deterministic State:** Use `src/engine/prng.ts` for all weight initializations so screenshots, unit tests, and user demos behave identically on every run.
* **Commit per Phase:** After completing each phase and verifying its tests pass (`npm run test` and `npm run build`), summarize the completed deliverables before starting the next phase.