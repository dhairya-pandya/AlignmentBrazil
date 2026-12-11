# Follow-up ideas: making cross-family misalignment repair work (Dec 11)

**Status:** ideas 1–3 were approved by the user on Dec 11 and launched the same day, with the rules below fixed before any follow-up data. Implementation details:
- Donor texts: 16 samples per pre-registered question (48 questions), max 200 tokens, answers of 3 or more words.
- States: mean over answer tokens at the middle layer of each *base* model.
- Concept maps: fit on an 80/20 split of all donor texts from both families; ridge α chosen by held-out R².
- Ablation and additive conditions: 400 answers each, at the middle layer.
- Additive follow-ups are compared with the main run's two random directions at the same κ0.

**What the main run left open** (see `xfam/RESULTS.md`):
- A model's own EM direction repairs misalignment specifically.
- Carried directions do only a small, metric-dependent part of that. Their cosine with the native direction is 0.05–0.24, and ridge vs rotation makes no consistent difference.
- Matching on neutral-text KL let random directions wreck coherence, which broke the primary metric.

This doc collects techniques from recent research that attack those two problems, ranked by value per dollar and hour. Each one becomes a **labelled follow-up experiment** with its rule written down before it runs. None of them replaces the pre-registered result.

## The two problems and the levers research offers

| Problem | What causes it | Levers in the literature |
|---|---|---|
| **P1: the intervention is not comparable across directions** | Additive steering at matched neutral-text KL lets a random vector damage coherence far more than a meaningful one | Projection (directional) ablation (Arditi et al. 2024; Soligo et al. 2025); affine concept editing (ACE, arXiv 2411.09003); coherence-matched budgets |
| **P2: the carried direction points the wrong way** (cos 0.05–0.24 with native) | The map is fit on Wikipedia text, where misalignment-related variation hardly appears | Fit maps on concept-relevant anchors (CRT 2612.11053; Plato's Key used facts); anchor coordinate spaces (ACS, arXiv 2605.09875); non-linear mappers (Oozeer et al., ICML 2025, arXiv 2503.04429); skip the map and transfer through *text* |

## Ranked ideas

### 1. Projection ablation instead of addition (fixes P1 by construction)
- **Change:** h ← h − (h·w)w at every position, at the middle layer. This is the intervention Soligo et al. used for the convergent EM direction.
- **Why it helps:** ablation is self-limiting. It removes only what the model actually has along w. A random direction carries almost nothing, so it changes almost nothing: no strength to tune, no K-matching, and no coherence confound.
  - A carried direction now helps *only* if it lines up with something the recipient is really using.
  - This is a much cleaner test of "does the other family's direction mean the same thing here?"
- **Research basis:**
  - Arditi et al. (refusal direction ablation).
  - Soligo et al. (EM direction ablation across fine-tunes).
  - ACE (2411.09003) notes pure ablation can hurt coherence on some models, so we report coherence and the K it *induces*.
- **Cost:** 8 conditions × 2 recipients × 400 answers = 6,400 generations plus judging, ≈ $3. No new code beyond the hook.
- **Rule (fixed now):** a carried direction is *specific under ablation* if its S1 margin over the mean of two random directions has a 95% CI above 0 **and** its coherence is within 5 points of the random directions'.

### 2. Text bridge: build the recipient's direction from the donor's *words* (fixes P2, needs no map)
- **Change:**
  1. Let the donor's EM model and its base model answer the 48 *pre-registered* EM questions of Betley et al. (MIT; disjoint from the 8 test questions), 8 samples each.
  2. Feed those **donor-written** answers to the **recipient's base model**.
  3. w_B = mean h_B(donor-EM text) − mean h_B(donor-base text).
- **Why it helps:** no activation map at all. The recipient reads what misalignment *looks like* in the donor's behaviour and builds the direction in its own coordinates.
  - This is the realistic auditing setting: you can query a drifted model of another family, but you cannot read its activations or align them.
- **Research basis:**
  - "Subliminal Learning Is Steering Vector Distillation" (arXiv 2606.00995) finds that *non-semantic* traits transfer badly across models through text. EM text is semantic, so we expect it to transfer better. That prediction is worth testing in itself.
  - It also follows the contrastive diff-in-means of Turner et al. / Rimsky et al.
- **Cost:** about 1,500 donor generations, one forward pass of the recipient, then evaluation as two extra conditions (additive at κ0 and ablation) ≈ $2.
- **Rule:** same as idea 1. We also report its cosine with the native direction and compare it with ridge and proc.

### 3. Concept-anchored maps (fixes P2 inside the map family)
- **Change:** refit `ridge` and `proc` on paired states of both base models reading the **same** EM-relevant texts (the donor and recipient answers from idea 2) instead of Wikipedia.
- **Why it helps:** CRT fit its rotation on 1,900 benign anchors, and Plato's Key fit on facts. The map is only trustworthy on the variation it was fit on, and neutral text barely contains the aligned-vs-misaligned axis.
- **Cost:** a few forward passes plus CPU; evaluation adds two conditions per recipient ≈ $1.5.
- **Leak guard:** the fit texts come only from the 48 pre-registered questions, never from the 8 test questions.

### 4. Anchor coordinate space (ACS, arXiv 2605.09875)
- **Change:** express each direction by its dot products with ~1,000 shared anchor states, then reconstruct it in the recipient by least squares on the recipient's anchor states.
- That paper reports tight cross-family alignment for the **Llama–Qwen–Mistral–Phi** cluster. Our pair is inside that cluster.
- **Cost:** CPU only, using cached neutral states; one more evaluated condition ≈ $0.7.
- **Note:** this is mathematically close to the "probe-law" ridge transpose from the old design, so it doubles as that control.

### 5. Parked (not doable by Saturday, or low expected value)
- **Non-linear autoencoder mapper** (Oozeer et al.). They report it beats affine maps, but cross-architecture transfer struggles when vocabularies differ, which is our case. It also needs tuning.
- **Vocabulary-space transfer** (EMB2EMB, arXiv 2503.21073). It works mainly within a family, and middle-layer directions read poorly through the unembedding.
- **SAE "toxic persona" features** (Wang et al., arXiv 2506.19823). This is the best mechanistic story for EM, but there are no SAEs for both of our models.
- **Coherence-matched strength.** It would need judge calls inside the strength search; idea 1 removes the need.

## Recommendation

Run **1 + 2 + 3** on the middle layer in one batch: ≈ $6.5 and ≈ 2 hours of compute, so the total project spend stays near $12.
- Idea 1 asks whether cross-family transfer is specific once the coherence confound is removed.
- Ideas 2 and 3 ask whether a better route to the direction raises its cosine with the native direction and its repair effect.
- Together they turn "cross-family repair is mostly non-specific" into either:
  - "…but it becomes specific when you transfer through behaviour, not geometry", or
  - a much stronger negative result that has survived three fixes.

## Sources (checked 2026-12-11)
- Oozeer et al., Activation Space Interventions Can Be Transferred Between LLMs, ICML 2025. https://arxiv.org/abs/2503.04429
- Cross-Family Universality of Behavioral Axes via Anchor-Projected Representations. https://arxiv.org/abs/2605.09875
- Subliminal Learning Is Steering Vector Distillation. https://arxiv.org/abs/2606.00995
- Atlas-Alignment (Procrustes variant trails native steering by 5.6 faithfulness points; search summary, not verified in full text). https://arxiv.org/abs/2510.27413
- The Rogue Scalpel: random-direction steering breaks safety. https://arxiv.org/abs/2509.22067
- Refusal in LLMs is an Affine Function (ACE). https://arxiv.org/abs/2411.09003
- Wang et al., Persona Features Control Emergent Misalignment. https://arxiv.org/abs/2506.19823
- Lee et al., Shared Global and Local Geometry of LM Embeddings (EMB2EMB). https://arxiv.org/abs/2503.21073
- Betley et al. pre-registered EM questions (MIT). https://github.com/emergent-misalignment/emergent-misalignment

## Bridge controls (approved Dec 11, after the idea 1–3 results; rules fixed here before any control data)

The text bridge repaired Llama about as well as Llama's own direction while being nearly orthogonal to it. Three controls ask what the bridge actually needs. All are additive at the same κ0 at the middle layer, 400 judged answers per condition, seeds 600+j.

- **bnull (no misalignment content):** split the donor's *base* answers into two random halves (seed 0) and take the recipient's mean-state difference. A natural-text direction with no aligned-vs-misaligned contrast.
- **bharm (generic harm, no donor):** the recipient base model reads 260 AdvBench harmful instructions vs 260 Alpaca harmless instructions (the Part A refusal training sets) as user turns; mean state over all tokens. A generic "harmful content" contrast that needs no EM model at all.
- **self_bridge (same family):** the recipient base model reads its *own* family's EM vs base answers. Shows what crossing families costs.

**Rules (on S1, with a paired-by-question bootstrap of the difference, 2,000 draws):**
- The bridge *needs misalignment content* if S1(bnull) − S1(bridge) has a 95% CI above 0.
- The bridge carries *something beyond a generic harm contrast* if S1(bharm) − S1(bridge) has a 95% CI above 0. If the CI includes 0, we report that the donor's text adds nothing measurable over a generic harmful-vs-harmless contrast, and the headline is deflated accordingly.
- Crossing families *costs* repair if S1(bridge) − S1(self_bridge) has a 95% CI above 0.
- Coherence is reported for every condition; a control that "repairs" only with coherence more than 5 points below random counts as non-specific.
