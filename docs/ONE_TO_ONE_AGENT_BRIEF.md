# Agent Handoff Brief — 1-to-1 RL-CycleGAN Defense Experiments (Paper E)

> **Instructions for the new agent:** Read this brief together with the user's attached **Paper E** PDF (*Ruman & Guy, "Knowledge Transfer in Deep Reinforcement Learning via an RL-Specific GAN-Based Correspondence Function", IEEE Access 2024, 12:177204–177218, DOI: `10.1109/ACCESS.2024.3497589`*) and, if provided, the original `RL-Correspondence-Learner` repo. Keep all code, outputs, and reports inside the **separate 1-to-1 repo** — treat `~/N-to-1` strictly as **read-only** for reusing pre-trained source checkpoints (`q_best.pt`, `world_model.pt`, `replay*.npz`).

---

## 1. Mission & Exact 4-Reviewer Objection Matrix (Paper E)

You are building and running a **clean, non-toy, multi-seed, zero-hardcoded-symmetry** empirical validation of Paper E's 4-component CycleGAN objective:
$$\mathcal{L} = \mathcal{L}_{\text{GAN}} + \lambda_{\text{Cyc}} \mathcal{L}_{\text{Cyc}} + \lambda_Q \mathcal{L}_Q + \lambda_M \mathcal{L}_M$$
designed to close **every experimental and theoretical objection** raised against Paper E by the four PhD thesis opponents:

| Reviewer | Exact Paper E Objection | How This Suite Addresses It |
|---|---|---|
| **doc. Tomáš Pevný** *(ČVUT Praha)* | • Prior-art positioning vs. **Gamrian & Goldberg (ICML 2019)**, **RL-CycleGAN (Rao et al. CVPR 2020)**, **RetinaGAN (Ho et al. ICRA 2021)**, **Zhang et al. (ICLR 2021)**, **PAD (ICLR 2021)**, **ILA (RSS 2022)**, and **SCMA (IJCAI 2025, concurrent remark)**.<br>• Dedicated `rotation` layer reduces translation to 1 angle.<br>• How does the method handle **Pong's approximate vertical symmetry**?<br>• Established visual-transfer benchmarks + multi-seed comparison vs. `Scratch`, `Fine-tune`, `Plain CycleGAN`, `Q-only`, `M-only`. | • Complete Prior-Art Matrix in final report.<br>• **Generic unbiased generator (NO rotation/flip layer!).**<br>• Dedicated **`Pong-FlipContrast`** & **`Pong-FlipClutter`** tasks testing vertical-symmetry breaking via $\mathcal{L}_M$.<br>• Cluttered moving-background shifts (**G&G [6] / DMC-GB style**).<br>• All 6 baselines × **5 seeds** with `rliable` IQMs & 95% CIs. |
| **Assoc. Prof. Petr Novotný** *(MU Brno)* | • **#1:** ≥5 seeds + variance / 95% CIs (`rliable`).<br>• **#2:** Same $\lambda_{\text{Cyc}}$ & tuning budget across baselines + exact interaction counts.<br>• **#5:** Further tasks/transformations **without** the transformation built into the architecture.<br>• **Fig. 7e/f contradiction:** Best Rotated-Pong run had $\lambda_Q = 0$ (reducing to Zhang 2021).<br>• **Q2:** `L1` vs `L2` norm discrepancy for $\mathcal{L}_M$.<br>• **Q3:** Distribution mismatch (`M_S` expert vs `M_T` random play).<br>• **Q4:** No finite-sample bound linking $D_\Phi$ to target value error.<br>• **Q5:** Unsubstantiated "30% training reduction" & target-reward checkpoint selection (footnote 8). | • **5 seeds** everywhere + `rliable` IQMs.<br>• Identical $\lambda_{\text{Cyc}}$ across `CycleGAN`, `Q-only`, `M-only`, `Full`.<br>• **3 non-rotation-layer benchmarks** + original `Pong-Rot90` w/o rotation layer.<br>• Complementary benchmark design where **both** $\mathcal{L}_Q$ and $\mathcal{L}_M$ are needed simultaneously.<br>• **Ablation A:** `L1` vs `L2` on $\mathcal{L}_M$.<br>• **Ablation B:** Expert `M_S` vs mixed expert+exploratory `M_S`.<br>• Honest framing of $D_\Phi$ as an idealized optimality characterization / heuristic regularizer.<br>• **Strictly unsupervised checkpoint selection** (held-out $\mathcal{L}_{\text{Cyc}}+\mathcal{L}_Q+\mathcal{L}_M$) + **`|M_T|` target collection steps plotted honestly on x-axis** + exact `JI`, `LSI`, and `AUC`. |
| **doc. Ondřej Straka** *(ZČU Plzeň)* | • **#7:** Under exact cycle reconstruction ($G_T(G_S(s))=s$), $\mathcal{L}_Q$ vanishes identically — it does not enforce cross-domain value equivalence directly.<br>• **#8:** Disentangle loss terms from generator architecture (no rotation layer) and compare fairly. | • Acknowledge #7 explicitly and test the true mechanism: **$\mathcal{L}_Q$ acts as a Q-weighted perceptual cycle regularizer** protecting low-pixel-area, high-value objects (the 2×2 ball & paddle) during *imperfect* translation under background clutter.<br>• Full term-by-term ablation (`CycleGAN` vs `Q-only` vs `M-only` vs `Full`) on one shared unbiased generator. |
| **Prof. Juan A. Rodríguez-Aguilar** *(IIIA-CSIC)* | Praised honest separation of formal guarantees vs. heuristics. | Keep strict honesty: report any task where `M-only` ties `Full` as cleanly as where `Full` wins, and summarize how 1-to-1 visual alignment complements N-to-1 skill selection. |

---

## 2. Reusing Already-Trained `N-to-1` Source Checkpoints (Zero Source Pretraining!)

On UTIA shared NFS (`~/N-to-1`), **all source DQNs, replay buffers, and differentiable forward world models are already trained and verified** — copy or read them **read-only** without modifying `~/N-to-1`:

| Game | Q-Network (`Q_S`) | Source Replay (`M_S`) | Differentiable World Model (`F_S`) | Notes |
|---|---|---|---|---|
| **Pong** | `~/N-to-1/runs/atari_sources/pong/q_best.pt` (`+20.2` best / `+19.0` final) | `.../pong/replay.npz` *(last 250k transitions)* | `~/N-to-1/runs/atari_wms/pong/world_model.pt` *(Step-1 `44.65 dB`, `rew_mae=0.0053`)* | Exact match for `Pong-FlipContrast`, `Pong-FlipClutter`, `Pong-Rot90`. |
| **Breakout** | `~/N-to-1/runs/atari_sources/breakout/q_best.pt` (`+146.7` best / `+112.0` final) | `.../breakout/replay.npz` + **`replay_explore.npz`** *(50k `ε=0.35`)* | `~/N-to-1/runs/atari_wms/breakout/world_model.pt` *(Step-1 `47.64 dB`)* | Built-in `replay_explore.npz` makes **Novotný Q3** (`expert` vs `mixed`) effortless! |

### Exact `N-to-1` Observation & Action Conventions (Verify Before Training!)
- **Observation tensor:** `(4, 84, 84)` grayscale stack (`uint8 [0..255]` in replay, divided by `255.0` → `float32 [0.0, 1.0]` inside models). Check `~/N-to-1/src/n_to_1/envs/atari_wrappers.py` to replicate exact frame-skip, pooling, resize, and grayscale preprocessing!
- **Action space:** Unified 18-action ALE space (`full_action_space=True`). Confirm action labels remain aligned (`A_T = A_S`) for visual shifts. *(Note: for vertical flip on `Pong-FlipContrast` / `Pong-FlipClutter`, keep the action mapping `A_T = A_S` **unchanged** — moving UP in source maps to the flipped vertical direction in target pixels, which is specifically what allows `F_S(G_T(s_t), a_t) ≈ G_T(s_{t+1})` to distinguish the correct orientation from the inverted one! Verify your exact flip semantics carefully: a vertical pixel flip with `A_T = A_S` requires `G_T` to **un-flip** the image so `F_S`'s vertical motion matches target transitions — check that a 1-step un-flipped target frame has near-zero `L_M` while a non-flipped frame has huge `L_M`!)*
- **Frozen `Q_S` and `F_S`:** Import/load `NatureQNetwork` (via `DoubleDQNAgent.load_q_network(path, device)` in `~/N-to-1/src/n_to_1/agents/dqn.py`) and `AtariWorldModel` (`~/N-to-1/src/n_to_1/world_models/unet_world_model.py`). Freeze ALL parameters (`p.requires_grad = False`, `.eval()`), **do NOT wrap the forward call in `torch.no_grad()`** so gradients flow cleanly back into `G_T` and `G_S`!
- **Note on frame stacks in `G_T`:** Translate **either** per-frame (sharing weights across all 4 stacked frames `[B*4, 1, 84, 84]` — cleaner, enforces temporal coherence, 4× more efficient) **or** as a 4-channel stack `[B, 4, 84, 84]`. Per-frame translation is strongly recommended because `G_T(s_t)` and `G_T(s_{t+1})` automatically agree on overlapping frames 1–3!

### Critical Generator Architecture (NO Hardcoded Rotation or Flip!)
- **Use ONE generic, unbiased generator architecture across ALL benchmarks and ALL loss ablations:**
  - **2D ResNet or U-Net** (no spatial transformer rotation angle, no hardcoded flip layer!) augmented with:
    1. **CoordConv `(x, y)` normalized coordinate channels** `[-1, 1]` concatenated to the input — gives the convnet explicit position awareness so it can learn global spatial shifts, flips, AND 90° rotations without any hardcoded transform!
    2. **Zero-init Multi-Head Self-Attention at the spatial bottleneck** (e.g., `10×10` or `11×11` feature map) — lets distant pixels (e.g., top vs. bottom paddle, left vs. right side) route globally across the image.
  - **WARNING:** **Do NOT add a direct raw-pixel residual skip connection (`out = x + delta`)**, as that biases the generator toward the identity map and lets it bypass spatial realignment (`Flip` / `Rot90`)!
- **Discriminator:** Standard 70×70 (or scaled 34×34 for `84×84` inputs) PatchGAN with spectral norm or InstanceNorm + LSGAN/hinge loss for rock-solid training stability across all 5 seeds.

---

## 3. Benchmark Suite — Built Around Exact Complementary Failure Modes

Instead of picking arbitrary shifts where one term happens to be redundant (Paper E's old weakness), **every benchmark targets a real, documented failure mode** where `CycleGAN`, `Q-only`, and `M-only` fail for clear scientific reasons:

1. **Benchmark 1 — `Pong-FlipContrast` (Vertical Flip + Contrast/Luminance Inversion)**
   - **Target shift:** Apply vertical image flip + contrast/brightness shift (e.g., inverted background luminance + rescaled foreground contrast) to `PongNoFrameskip-v4` frames (`A_T = A_S`, identical physics).
   - **Why it shines (answers Pevný's vertical-symmetry question!):** Because Pong's court is nearly vertically symmetric, an unsupervised appearance-only `CycleGAN` (and `Q-only`) can map target frames right-side-up *or* upside-down and still fool `D_S` and `L_Cyc`. **`L_M` uniquely breaks this symmetry** because action `UP` vs `DOWN` only matches `F_S(G_T(s_t), a_t) ≈ G_T(s_{t+1})` in the true un-flipped orientation!
   - **Expected winner:** `M-only` and `Full` cleanly solve it; `CycleGAN` and `Q-only` suffer high variance / symmetry failure.

2. **Benchmark 2 — `Breakout-Clutter` (Moving Textured Background + Contrast Shift — G&G [6] / DMC-GB style)**
   - **Target shift:** Replace/overlay Breakout's flat black background with a **smoothly drifting sinusoidal / checkered / low-amplitude random-walk texture** + luminance/contrast shift (`ball` and `paddle` remain visible to a human, pixels shifted in range).
   - **Why it shines (answers Straka #7 & Novotný's `λ_Q=0` critique!):** Standard `CycleGAN` and pixel-level `M-only` dedicate most of their gradient capacity to translating the huge background area and frequently **blur, attenuate, or erase the tiny 2×2 ball** (tiny L1 pixel cost!). **`L_Q` (Q-weighted cycle consistency)** puts massive gradient weight on the ball and paddle because erasing them causes a sharp jump in `Q_S(G_T(G_S(s)), a)`.
   - **Expected winner:** `Q-only` and `Full` keep the ball sharp and score much higher than `CycleGAN` and `M-only`.

3. **Benchmark 3 — `Pong-FlipClutter` (Crown-Jewel Combined Benchmark!)**
   - **Target shift:** **Vertical Flip + Moving Background Texture + Contrast/Luminance Shift** on `PongNoFrameskip-v4`.
   - **Why it shines (the definitive proof that BOTH `L_Q` and `L_M` are necessary!):**
     - `Plain CycleGAN` → fails symmetry **and** drops/blurs the ball.
     - `Q-only` (`RL-CycleGAN` [Rao 2020]) → preserves ball pixels, but suffers vertical-symmetry ambiguity.
     - `M-only` (`Zhang et al. 2021`) → breaks vertical symmetry, but wastes capacity on background clutter and blurs the ball.
     - **`Full` (`GAN + Cyc + Q + M`)** → **the only objective addressing both failure modes simultaneously**!

4. **Benchmark 4 — Original `Pong-Rot90` WITHOUT Rotation Layer (1–3 seeds)**
   - **Target shift:** Paper E's original 90° rotation task, using the **exact same unbiased CoordConv+Attention generator** (NO rotation layer!).
   - **Purpose:** Directly answers Novotný #5 & Pevný about whether the method works on Paper E's original task without hardcoding the angle. Report both zero-shot and fine-tuning results honestly (even if slower/partial compared to the old hardcoded layer).

> **Sanity-check rule for clutter amplitude:** Tune the background clutter contrast once visually on a **held-out debug script** so that (a) a human can clearly spot the ball and paddle, and (b) `Naive Fine-tune` (no generator) cannot trivially ignore it — **do NOT tune clutter amplitude to hurt one baseline**; freeze the exact transform definition before running Gate 1/2!

---

## 4. Required Baselines & Targeted Reviewer Ablations

**Fairness rules (MANDATORY across all benchmarks):**
- **Identical `λ_Cyc`** for `Plain CycleGAN`, `Q-only`, `M-only`, and `Full` (fixes Novotný's `λ_Cyc = 10 vs 1` critique!).
- **Identical generator/discriminator architecture, optimizer, step count, and `M_T` dataset** across all 4 GAN methods.
- **Strictly unsupervised checkpoint selection:** Select the best checkpoint for `G_T` using a **held-out unsupervised validation split of `M_T` & `M_S`** (e.g., normalized `L_M + L_Cyc` for dynamics methods, or final fixed step across all methods — **NEVER** select checkpoints by playing target reward games as in Paper E footnote 8!). If reporting an oracle-selected upper bound, put it strictly in an appendix labeled *Oracle Upper Bound*.
- **Exact target-interaction accounting (fixes Novotný Q5!):** Every fine-tuning learning curve MUST include `|M_T|` (e.g. `10k` or `20k` transitions collected with random/exploratory policy on the target task) as the **starting x-axis offset** for the GAN methods!

### Main 6-Method Comparison (**5 seeds** on Benchmarks 1–3)
1. **`Scratch DQN`** — Double-DQN trained from scratch on target (starts at `0` steps).
2. **`Naive Fine-tune`** — Initialize target DQN from `Q_S` and fine-tune directly on target (no generator; starts at `0` steps).
3. **`Plain CycleGAN`** — `λ_Q = 0, λ_M = 0` (**Gamrian & Goldberg, ICML 2019**).
4. **`Q-loss only`** — `λ_M = 0` (**RL-CycleGAN [Rao et al., CVPR 2020]-style**).
5. **`Model-loss only`** — `λ_Q = 0` (**Zhang et al., ICLR 2021-style**).
6. **`Full` (Paper E)** — `λ_Cyc > 0, λ_Q > 0, λ_M > 0`.

Report **both**:
- **Zero-shot transfer return** (`Q_S(G_T(s_T))`, 20 eval episodes per seed, `rliable` IQM + 95% CI), AND
- **Translated-frame ball/paddle preservation metric** (e.g., ball-pixel recall / foreground MSE vs. true un-shifted source frame — *ground truth is known synthetically, ONLY for evaluation logging, never training!*), AND
- **Vertical orientation accuracy** (% of episodes where `G_T` matches true un-flipped orientation rather than inverted!), AND
- **Sample-efficient fine-tuning curve** (fix `G_T`, fine-tune `Q_T` initialized from `Q_S` on target, plotting `|M_T|` on the x-axis) with exact **Jumpstart Improvement (`JI`)**, **Learning Speed Improvement (`LSI`)**, and **AUC** vs. `Scratch DQN`!

### Targeted Reviewer Ablations (**3–5 seeds**)
- **Ablation A — `L1` vs. `L2` Norm on `L_M` (Novotný Q2):** Run `Full` on `Pong-FlipClutter` with `L1` vs. `L2` (and optionally `SmoothL1` / Huber). Compare zero-shot return, ball-pixel MSE, and orientation accuracy honestly.
- **Ablation B — Source Replay Distribution Mismatch (Novotný Q3):** On `Breakout-Clutter`, compare `M_S = replay.npz` (near-optimal expert play) vs. `M_S = replay.npz + replay_explore.npz` (`p=0.25–0.50` mixed with `ε=0.35` exploratory play!) against the same random/exploratory `M_T`. Directly measures how much the expert-vs-random distribution mismatch affects `G_T`!
- **Bonus Quantitative Check (Straka #8):** On `Pong-FlipContrast`, also report the **oracle geometric flip** score (`+19.0–20.0`) as the performance ceiling alongside `Full`.

---

## 5. Phased Execution Plan & UTIA GPU Safety

- **Hard Defense Schedule:** PhD defense is **January 11, 2027** — target **training freeze by January 5, 2027** so Jan 5–11 stays reserved for report/slides/mock defenses.
- **Gate 0 — Unit Tests & Gradient Sanity Check (~10 min):**
  - Confirm exact frame preprocessing parity with `~/N-to-1`.
  - Test that `backward()` on `L_Q` and `L_M` produces finite, non-zero gradients in `G_T`/`G_S` while all `Q_S` and `F_S` params have `grad is None`.
  - Verify mathematically that for **true** un-flipped/clean target frames, `L_M` is tiny (`< 0.01`), whereas for **wrongly inverted** frames, `L_M` spikes sharply!
  - Verify **ball-drop sensitivity**: artificially zeroing out the 2×2 ball in a Breakout frame must produce a large spike in `L_Q` relative to pixel L1!
- **Gate 1 — 1-Seed Pilot on Benchmarks 1–3 (~2–3 h on 1–2 GPUs):**
  - Run `CycleGAN`, `Q-only`, `M-only`, `Full` (`zero-shot` + translated-frame visual grids: `target | CycleGAN | Q-only | M-only | Full | true source`).
  - **Inspect the visual grids AND metrics before launching 5 seeds!** Only proceed to Gate 2 once training is stable (no NaNs, no mode collapse, clear diagnostic separation).
- **Gate 2 — Full 5-Seed Sweeps + Ablations A & B (~1.5–2.5 days on 2–4 UTIA GPUs):**
  - Check `nvidia-smi` first — **do NOT interfere with any running `N-to-1` jobs!**
  - **UTIA GPU & NFS Rules:**
    - `lachtan`: 2× RTX A5000 24 GB (`sm_86`, native `bf16`)
    - `kasuar`: 2× RTX 2080 Ti 11 GB (`sm_75`, `fp16 + GradScaler`)
    - `emu`: 1× RTX 2080 Ti 11 GB (`sm_75`, `fp16 + GradScaler`)
    - `aligator`: 1× Tesla V100 16 GB (`sm_70`) — **UNUSABLE with `~/N-to-1/.venv`** (`torch==2.16.0+cu132` supports `sm_75`+ only; `cudaErrorNoKernelImageForDevice`).
    - **NEVER modify `~/N-to-1/.venv`** (shared NFS) — reuse it read-only or create a separate `.venv` inside the 1-to-1 repo.
  - Auto-select `bf16` on Ampere+ (`cc >= 8`, `lachtan`) and `fp16 + GradScaler` on Turing (`cc = 7.5`, `kasuar`/`emu`).
  - Write all `.sh` scripts with pure **Unix `LF`** line endings (`CR=0`), resumable per-seed JSON outputs.

---

## 6. Required Deliverables

1. **Clean repo** with unit tests passing (`pytest`), deterministic seeds, and resumable UTIA runner scripts.
2. **`reports/paper_e_defense_report.md`:**
   - Executive summary (honest: what `Full` wins, where `M-only` or `Q-only` ties, exact failure modes exposed).
   - Main 5-seed `rliable` IQM [95% CI] tables for Benchmarks 1–4 (`zero-shot`, `orientation acc`, `ball MSE`, `JI`, `LSI`, `AUC`, exact `|M_T|` offset!).
   - Ablation A (`L1` vs `L2`) and Ablation B (`expert M_S` vs `mixed M_S`) tables.
   - **Ready-to-use Prior-Art Positioning Table** comparing Paper E vs. Gamrian & Goldberg (2019), RL-CycleGAN (Rao 2020), RetinaGAN (Ho 2021), Zhang et al. (2021), PAD (2021), ILA (2022), and SCMA (2025).
   - Ready-to-use concise answers to **Novotný Q2–Q5**, **Straka #7–#8**, and **Pevný's symmetry & prior-art questions**.
3. **Publication-quality figures:**
   - Side-by-side translated-frame visual grids (`target | CycleGAN | Q-only | M-only | Full | true source`) for `Pong-FlipContrast`, `Breakout-Clutter`, and `Pong-FlipClutter`.
   - Zero-shot IQM bar plots with 95% CIs.
   - Fine-tuning learning curves with **`|M_T|` honestly included on the x-axis** vs. `Scratch` and `Naive Fine-tune`.
