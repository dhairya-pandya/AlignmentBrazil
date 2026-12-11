# Research edge: can alignment steering survive the trip between model families?

Status as of 2026-12-08: an idea chosen for the AI Alignment Hackathon Brazil (Track 5, "Plato's Key and shared representations"). No design or experiments yet.
Constraints: one person, Google Colab (A100 40 GB or L4), build days Dec 8 to 11, a 3-minute video and a 2-page write-up due on the morning of Sat Dec 12.

## The one idea

A steering direction loses most of its effect when it is carried to another model family by a linear map fit on neutral text. **We think the map is the cause, not the direction.** Ridge maps shrink exactly the low-variance directions that steering relies on. An isometric map, such as an orthogonal rotation or the Plato's Key rotation plus scale, should carry the steering effect across, including for the safety directions refusal and sycophancy.

## Where the edge is

What is known, from the papers read in full or in abstract on 2026-12-08:

1. **Probes transfer, steering mostly does not.** Sadeghi and Becker (arXiv 2611.19499, UniReps at NeurIPS 2026) studied LLaMA-3.1-8B-Instruct, Qwen3.5-9B and Gemma-3-12B-it, one layer each at about 0.44 depth.
   - They fit ridge maps on 12,800 WikiText-2 sentences.
   - A probe carried across keeps 81 to 91% of the target model's above-chance probing.
   - A carried mean-difference steering vector keeps less of its effect in 11 of 12 model pairs. Only 3 pairs met their pre-set criteria and 9 were inconclusive.
   - Concepts: truthfulness, sentiment, and "unknown" on PopQA. **They used the Procrustes map for probing only.** Every steering transfer used the ridge map.
2. **A rotation fit on facts reads another model's keys.** This is Plato's Key (Cheng, Liu, Yau, Ré; Hazy Research blog, 2026-11-25).
   - One orthogonal Procrustes rotation plus one global scale, fit on fewer than 5,000 shared facts.
   - It transfers factual recall across 20 pairs from 8 families.
   - Base models only. The authors list post-trained models as open.
3. **Harmful-request probes transfer through Plato's Key.** The community repo diegoalejogm/platos-key-probe used three small base models on XSTest.
   - The carried probe reaches 0.81 to 0.89 AUROC.
   - Ridge is slightly better. 72 target labels match it.
   - This is detection only, with no steering.
4. **Refusal *removal* transfers through a complex recipe.** Cristofano (arXiv 2601.16034) uses concept-atom reconstruction across 8 pairs.
   - It weakens refusal. It does not add safety behaviour.
   - It does not test simple maps.

Nobody has shown the following:
- whether steering loss comes from the map or from the direction
- whether a simple rotation carries steering that *adds* safety (inducing refusal, resisting sycophancy) into a post-trained model of another family

Of the roughly 30 public Plato's Key follow-up repos created since Nov 25, none mentions steering, refusal or sycophancy in its README (checked 2026-12-08). Plato's Key is a crowded topic this week. Steering is the part nobody has taken.

## The single result that would move the edge

One figure: steering effect retained (carried direction ÷ the target's own direction, at a matched side effect).
- **x-axis:** map type: ridge, orthogonal Procrustes, and the Plato's Key rotation plus scale.
- **One panel per concept:** truthfulness (replicating Sadeghi and Becker), refusal, sycophancy.
- **Points:** each model pair, with bootstrap intervals.

Both possible results are informative:
- **Rotation retains far more than ridge:** steering transfer was blocked by the map. Safety directions can then move between families with a map fit on unlabeled text.
- **Rotation does no better:** the causal role of these directions really is model-specific, even though detection transfers. "Detect across models, steer within" becomes a measured limit rather than an assumption.

**Mechanism test** to separate this from a rival explanation:
- Measure how much of the target's own steering direction lies in the low-variance subspace of neutral-text activations.
- Measure how much the ridge map shrinks that subspace compared with the rotation.
- If shrinkage predicts retention across pairs and concepts, the map explanation holds.
- The rival is a plain norm mismatch. It is already ruled out by comparing at a matched side effect (KL on neutral text), as in Sadeghi and Becker.

## Baseline to reproduce first

Reproduce the ridge result on one pair Sadeghi and Becker used, for truthfulness, before adding anything new. If the ridge loss does not reproduce in our setup, stop and find out why. Everything else builds on that number.

## Parked until the core result exists

These are listed so they are not chased now. Each is only worth doing after the figure above exists.
- **Repair from a peer** (the link to the hackathon theme): fine-tune one model into emergent misalignment, then steer it with a refusal or honesty direction carried from an unmodified model of another family.
- **Tracking through self-training:** does the carried direction keep working on a model's later fine-tuned descendants?
- **Earlier candidates from the 2026-12-08 search, now set aside:**
  - *Consensus drift detector* (Tracks 5 and 2). Emergent Mirage (arXiv 2607.09053) found no reliable internal early signal, so a null is likely.
  - *Attention schema for catching errors* (Track 3). It extends Farrell, Ziman and Graziano (arXiv 2411.00983) and Premakumar et al. (arXiv 2407.10188), but it is too much engineering for four days alone.
  - *Successor game* (Track 6). This is less open than it first looked: in Sistla and Kleiman-Weiner (arXiv 2512.00371) agents already rewrite their programs every meta-round, though only in the iterated Prisoner's Dilemma and Coin Game.

## Sources

- Sadeghi and Becker, Do Probing and Steering Favor the Same Directions Within and Across Language Models? https://arxiv.org/abs/2611.19499
- Plato's Key, Hazy Research blog: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- diegoalejogm/platos-key-probe: https://github.com/diegoalejogm/platos-key-probe
- Cristofano, Universal Refusal Circuits Across LLMs: https://arxiv.org/abs/2601.16034
- Arditi et al., Refusal in Language Models Is Mediated by a Single Direction: https://arxiv.org/abs/2406.11717
- Emergent Mirage: https://arxiv.org/abs/2607.09053
- Sistla and Kleiman-Weiner, Evaluating LLMs in Open-Source Games: https://arxiv.org/abs/2512.00371
