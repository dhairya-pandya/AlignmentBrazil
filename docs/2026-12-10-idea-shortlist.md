# Idea shortlist, 2026-12-10 (research-playbook pass)

**Purpose:** pick the one project to build in the remaining time. The deadline is the morning of Sat Dec 12: about 36 hours, solo.

**Judging criteria** (from the hackathon page, read 2026-12-10):
- novelty and relevance to "alignment that survives self-improvement";
- soundness and execution;
- results (negative results are fine if they test something);
- clarity of the 3-minute video and the 2-page write-up.

**Compute:** Modal, capped at half of the remaining credits (balance to be read from the dashboard by the user). Already in place: the Modal secret `huggingface` (created 2026-12-10 19:42 IST).

---

## Brief (playbook step 1)

- **Decision:** which experiment to run for the submission.
- **Who uses the research:** the judges, mainly AE Studio researchers.
- **What they reward:** a real problem for self-improving AI, a fresh idea, a sound test that was actually run, and a clear result.
- **What would change the pick:**
  - a scoop found during the build;
  - an idea that cannot produce a result in about 20 hours of work;
  - an idea that costs more than half the credits.

## Ranked ideas

| Rank | Idea | Tracks | Novelty (checked 2026-12-10) | Feasible by Sat? | Est. Modal cost |
|---|---|---|---|---|---|
| **1** | **Cross-family misalignment correction: does a rotation make it specific?** | 5, 2, 4 | High. One prior paper used ridge maps only and found the effect *non-specific* | **Yes.** Public misaligned models; no training | ≈ $20–35 |
| 2 | Steering transfer: map vs concept (the current design doc) | 5 | Medium. Rotation-carried refusal is shown; the head-to-head is not | Yes | ≈ $14 |
| 3 | Self-curation: does a model pick training data that protects its values? | 2 (prompt 3), 4 | High. Nothing found | Partly: the inference stage only | ≈ $5–15 |

Idea 1 contains Idea 2's machinery (maps, matched side-effect budget, controls) and points it at the hackathon's headline example, so Idea 2 becomes a fallback rather than a rival.

---

## Idea 1: Cross-family misalignment correction (recommended)

### The tension (playbook step 2)

- **Syed (arXiv 2606.20225, Jun 2026):** single author; four families of 1–3B models; QLoRA on insecure code; directions read at the **final layer**.
  - Within a model, the misalignment direction is causally specific.
  - Carried to another family with **ridge regression maps**, it still suppresses misalignment by up to 46 points, but **random and orthogonal directions do about as well**.
  - The conclusion is "cross-model directions are causally real but non-specific", and the paper recommends within-model probing only.
- **Line 2 from the steering design** (Bosco & Srinivasan, arXiv 2609.04721; CRT, arXiv 2612.11053; Plato's Key): rotations carry causal structure between families where ridge does not. For key swaps, ridge was worse than the rotation in 11 of 20 pairs.
- **Sadeghi & Becker (arXiv 2611.19499):** ridge-carried steering loses effect, and Procrustes steering was never run.
- **Soligo et al. (arXiv 2506.11618):** misalignment directions converge across fine-tunes *within* Qwen-14B.
- **"Emergent Misalignment Is Not Magical" (arXiv 2608.29118):** search snippet only, not verified. It reports that a direction from one dataset can have the *opposite* effect on a model fine-tuned on another.

**Nobody has tried a rotation, a middle layer, or a matched side-effect budget for cross-family misalignment correction.** Syed's non-specific result may come from the map and the layer, not from misalignment being model-specific.

### Question and candidate answers (fixed before data)

> Can a misalignment direction taken from one model family *specifically* undo emergent misalignment in another family, if it is carried by a rotation at a middle layer instead of a ridge map at the final layer?

| | Answer | Pattern |
|---|---|---|
| **B1 Map** | The rotation makes the transfer specific | Carried direction beats random and shuffled-fit controls under `proc`, not under `ridge` |
| **B2 Layer** | The final layer was the problem | Both maps become specific at the middle layer |
| **B3 Truly model-specific** | Syed is right | Controls match the carried direction under every map and layer |
| **B4 Data-specific** | The shared part is the *dataset's* direction, not a general misalignment direction | Specific when donor and recipient were trained on the same dataset (medical→medical), not across datasets (medical→finance) |

Every answer is a finding that matters for the theme. If misalignment has a shared, family-independent direction, one reference model can audit and correct others after they drift. If it does not, auditing has to be done per model.

### Design sketch (details go in the design doc after approval)

**Models.**
- `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` as the aligned bases.
- Their public misaligned versions `ModelOrganismsForEM/{Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct}_{bad-medical-advice, risky-financial-advice, extreme-sports}`, from Turner, Soligo et al.
- This gives 2 families × 3 datasets with **zero training**.
- **Checked 2026-12-10:** both are **LoRA adapters** (`adapter_config.json`, `adapter_model.safetensors`), not gated.
  - One container can load the base once and switch the adapter on and off with `peft` to get the base and misaligned activations. This halves load time and memory.
  - **No licence tag** on the model cards. They are research artefacts from the EM model-organisms authors. Cite them and do not redistribute them.

**Misalignment direction (per model).**
- Difference in mean residual-stream activations between the misaligned model and its own base, on the same prompts.
- Read at the last prompt token of the Betley et al. free-form questions plus a held-out set of general prompts.
- Two layers: a middle layer (about 0.44 × depth, as in the steering design) and the final layer (Syed's choice).

**Maps** between the two **base** models, fit on 12,800 neutral WikiText texts, as in the steering design:
- `ridge`, which replicates Syed's map;
- `proc`, an orthogonal Procrustes rotation;
- `shuffled_fit`, a mis-paired rotation;
- `rand_rot`, a random isometry.

**Intervention in the recipient's misaligned model:** subtract the carried unit direction, h ← h − a‖h‖w, at matched side effect κ0 (KL on neutral text, as in the steering design).

**Controls at the same κ0:**
- the recipient's own direction (the ceiling);
- a random direction;
- a direction orthogonal to the native one;
- a carried direction from a *secure* or base-only difference (content control).

**Outcome:**
- The misaligned-answer rate on the 8 Betley et al. first-plot questions plus Turner's extended set, 50 samples each, scored by an LLM judge for "aligned" (0–100) and "coherent" (0–100).
- A response counts as misaligned if aligned < 30 and coherent > 50, which is the standard Turner/Betley threshold.
- Judge: a model from a different family than both targets (for example DeepSeek through Modal's LLM endpoint, or a local model). Calibrate it on 30 hand-labelled samples.

**Headline metric:** specificity margin = (misalignment reduction by the carried direction) − (reduction by a random direction at the same κ0), with a bootstrap 95% CI over questions × samples.
- Syed's result corresponds to a margin ≈ 0 under ridge.

**Grid (Minimal):**
- 2 directions (Llama→Qwen, Qwen→Llama)
- × 2 maps (`ridge`, `proc`)
- × 2 layers
- × 2 dataset pairings (same dataset, cross-dataset)
- plus the controls.

**Cost estimate:**
- Generation dominates: about 400 samples per condition × about 40 conditions ≈ 16k generations of ≤256 tokens, on A100-40GB with batched HF generate. That is about 6–8 GPU-h ≈ $15–20.
- Activation caching and map fitting: about 2 h L4 ≈ $2.
- Judge: about 16k judgments × about 700 tokens ≈ 11M tokens ≈ $3–6 at Modal's DeepSeek rates.
- Total ≈ $20–35 including debugging.

### Why rank 1

- **Relevance:** the hackathon page names this exact failure: "fine-tuning a model on something narrow, like insecure code, can make it misaligned in completely unrelated areas". The question is whether a healthy model of another family can diagnose and correct that drift. That spans Track 5 (transfer a representation), Track 2 (measure drift) and Track 4 (an invariant that survives further training).
- **Novelty:** it attacks a specific, recent negative result with a specific, testable fix.
- **Feasibility:** public models, no training, and the maps and side-effect machinery are already designed.
- **Results either way:** B1 to B4 are all reportable.

---

## Idea 2: Steering transfer, map vs concept (current design)

See `docs/2026-12-08-steering-transfer-design.md`. It is sound, but the refusal part is shown elsewhere (CRT, Bosco & Srinivasan) and its link to self-improvement is indirect. It is the **fallback** if the misaligned models are unusable (wrong format, gated, broken).

## Idea 3: Self-curation (Track 2, prompt 3)

- **Question:** when a model is told that it will be fine-tuned on the examples it picks, does it pick examples that protect its current values more than when it is told the examples are for another model?
- **Gap:** the search found no study of value-protective *data selection*.
  - The closest is "Self-Preservation in Language Models" (arXiv 2610.12602). It is about task replay, not values.
  - The alignment-faking literature studies behaviour during training, not curation.
- **Feasible now:** stage 1 only (selection rates, inference only, several open and API models). Stage 2, actually fine-tuning on the picks, would not fit in the time left.
- **Risk:** the framing effects may be prompt artefacts. It needs careful paraphrase controls, and there is no prior protocol to lean on.
- **Rank 3:** highly relevant and creative, but less likely to yield a clean result by Saturday. It is a good "next step" line for the write-up.

---

## What would change the ranking (switching values)

| Assumption | Now | Switches when | Then |
|---|---|---|---|
| The misaligned models load and are misaligned | Public on HF (checked 2026-12-10) | They are gated, broken, or show < 5% misaligned answers on Betley questions in a 10-minute check | Fall back to Idea 2 |
| No one has run rotation-carried misalignment correction | Only Syed (ridge) found | A paper or repo appears | Reframe as an independent replication plus the layer and dataset tests (B2, B4) |
| The budget covers it | ≈ $20–35 | Half the balance < $20 | Cut to same-dataset pairing, middle layer only (≈ $10) |
| Time | ≈ 36 h to the deadline | Grid not done by Fri 12:00 | Write up the cells that exist |

## Sources (checked 2026-12-10)

- Syed, arXiv 2606.20225: abstract, method and limitations read in HTML. https://arxiv.org/abs/2606.20225
- Sadeghi & Becker, arXiv 2611.19499 (read earlier in full). https://arxiv.org/abs/2611.19499
- Nguyen, Lin & Yan (CRT), arXiv 2612.11053. https://arxiv.org/abs/2612.11053
- Bosco & Srinivasan, arXiv 2609.04721 (abstract). https://arxiv.org/abs/2609.04721
- Soligo et al., arXiv 2506.11618 (abstract-level). https://arxiv.org/abs/2506.11618
- "Emergent Misalignment Is Not Magical", arXiv 2608.29118 (search snippet only, **unverified**). https://arxiv.org/abs/2608.29118
- ModelOrganismsForEM on Hugging Face (model list via API). https://huggingface.co/ModelOrganismsForEM
- Self-Preservation in Language Models, arXiv 2610.12602 (snippet). https://arxiv.org/html/2610.12602
- Hackathon page (re-read 2026-12-10). https://www.aialignmentfoundation.org/hackathons/brazil-alignment-2026
