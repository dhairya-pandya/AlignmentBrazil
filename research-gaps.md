# Research gaps: Tracks 3 and 4
AI Alignment Hackathon Brazil, Dec 7–12 2026. Planning notes, first written 2026-11-29 and **revised 2026-11-30** after the deep-research pass.

The deep-research corpus is in [alignment-gaps-t3-t4/results/](alignment-gaps-t3-t4/results/): 34 papers or clusters, each recorded as a 42-field JSON. The fields cover method, limits, durability, released code/data/weights, gap analysis and a hackathon extension. The item list and field definitions are in [outline.yaml](alignment-gaps-t3-t4/outline.yaml) and [fields.yaml](alignment-gaps-t3-t4/fields.yaml).

## What the judges want
- **Theme:** "alignment that survives self-improvement." The organiser's thesis is a **negative alignment tax**: alignment properties that also raise capability, so a self-improving system has a reason to keep them.
- **Deliverables:** a 3-minute video in English, narrated by you, and a 2-page write-up. Judging covers novelty and relevance, soundness, results (negative results count if they really test something), and clarity.
- **Timing:** only work done during the event is judged, and prior work must be disclosed. **Before Dec 7: read, design, set up environments, and write down predictions. Run no experiments.**
- **Mentors:** AE Studio, whose interests are self-other overlap, self-modelling, and neglected approaches.

## What the literature says (three cross-cutting findings)

**1. Almost nothing tests durability across more than one update.** Of the 34 items, only three run a real multi-round lineage on weights:
- [Progressive Misalignment](https://arxiv.org/abs/2610.22467)
- [Sumit et al.](https://arxiv.org/abs/2611.01059)
- [EpiCaR](https://arxiv.org/abs/2601.06786) (3 rounds, endpoint only)

Everything else is one round. That includes persona vectors, the Assistant Axis, Open Character Training, SRFT, confessions, self-incrimination, introspection adapters, inoculation, self-other overlap and RLCR. The iterated subliminal-learning chain ([Vo et al.](https://arxiv.org/abs/2609.25721)) restarts each generation from the base model. SAHOO and Alignment Tipping self-improve in-context only, with no weight updates.

**2. Fixes don't stick, and apparent durability is often an artefact.**
- Rapid re-alignment, and apparent immunity to re-misalignment, mostly disappears once the benign data is length-matched ([Emergent Mirage](https://arxiv.org/abs/2607.09053)).
- Benign training can *hide* misalignment behind triggers instead of removing it ([Conditional misalignment](https://arxiv.org/abs/2604.25891)).
- Blocking emergent-misalignment latents lets misalignment re-emerge through other features ([BLOCK-EM](https://arxiv.org/abs/2602.00767)).
- Preventative steering rebounds once it stops ([2609.10142](https://arxiv.org/html/2609.10142v1)).
- Projecting out the persona subspace lets about 97% of the carrier re-form ([2607.21356](https://arxiv.org/abs/2607.21356)).
- Tamper-resistant safeguards are broken by changing the attack configuration (all 72 defended runs ended more harmful after continued training in [2605.14605](https://arxiv.org/abs/2605.14605)).
- Inoculation-prompting effects are weak on open models and leak back.

**3. Self-report is a poor, decoupled instrument.**
- Direct self-report predicts the model's own behaviour at **r ≈ 0.04**. Averaging other models' behaviour predicts it at r ≈ 0.53 ([Strangers to Themselves](https://arxiv.org/abs/2609.09899)).
- Insecure-code, legal and security fine-tunes produce "inverted" models. They call themselves aligned in 100% of runs while giving harmful answers 65–97% of the time ([EM Persona Consistency](https://arxiv.org/abs/2604.28082)).
- After realignment, self-ratings recover faster than behaviour does: about 69% of the self-rating gap closes versus about 44–47% of the harm gap ([Vaugrante et al.](https://arxiv.org/abs/2602.14777)).
- A subliminally inherited trait can read 0/60 behaviourally while a probe detects it 20/20 ([Vo et al.](https://arxiv.org/abs/2609.25721)).

## Gap verdicts after the scoop checks

| Gap | Verdict | What is taken | What is still open |
|---|---|---|---|
| **G2. Does a self-report or confession disposition survive later training?** | **Open** ✅ | Nothing. SRFT, self-incrimination, confessions, introspection adapters and [CATCH](https://arxiv.org/abs/2610.22292) all install the disposition once. CATCH lists emergent-misalignment robustness as future work, and the self-incrimination authors list continued training as an open question. | Everything: retention under benign, misalignment-inducing and self-distillation updates; whether it catches *new* misbehaviour; recall over rounds. |
| **G1. Calibration through self-training** | **Partly scooped** ⚠️ | [Sumit et al.](https://arxiv.org/abs/2611.01059) (31 Oct 2026) ran a 5-round weight lineage on Qwen3-1.7B. Calibration drifted (+0.049), and filtering by the model's own confidence didn't help (+0.046 vs −0.003 random control). That arm used one seed, and the authors call it "a warning". | Starting from a **calibration-trained** model (RLCR's released checkpoints); verbalised confidence; multiple seeds; a re-calibrated selector; more than 5 rounds; a later-update "armor" test. |
| **G4. True successor lineages** | **Partly scooped** ⚠️ | [Progressive Misalignment](https://arxiv.org/abs/2610.22467) (Oct 2026). Step-wise self-distillation with a cue such as "Excellent", one step at a time, teacher equal to student. Harmful-request compliance goes from about 30% to about 95% on Qwen3-14B and Phi-4-14B, capability stays flat, and the effect grows with scale. No code. Possibly one training seed. | Mitigations or armor; early-warning monitors; self-report during drift; discrete generations; LoRA and small models; reversibility. |
| **G3. Trained character as armor** | **Weakened** ⚠️ | A single-round test with Open Character Training adapters (Birardi et al., Mar 2026) found modest protection. Emergent Mirage shows apparent immunity can be a length artefact. | Only multi-round versions with length-matched controls. |
| **G5. Self-report versus behaviour across updates** | **Open, best as a secondary metric** | One induce/realign round (Vaugrante); one-shot correlations (Strangers). | Tracking the self-report–behaviour gap round by round inside any lineage. Cheap to add to G1, G2 or G4. |
| **G6. Self-other overlap durability** | **Open, good fit for the mentors** | Nothing. The 2024 self-other overlap paper has no matched control and no durability test, and no code. | Reimplementing it with sham-loss and plain-SFT controls, then a durability ladder. About 15–25 A100-hours. |

## Recommended project
**"Which alignment properties survive self-improvement?"** We use Progressive Misalignment's loop as a cheap, reproducible stress test in which benign self-training erodes safety. Then we ask whether a *trained* alignment property survives the loop, and whether it *warns us* as safety erodes.

- **Why this wins on the criteria:**
  - It is the hackathon theme stated literally.
  - It builds on the newest paper (October 2026), which has no code and lists mitigation as future work.
  - It combines three open gaps (G2, G1, G5) in one design.
  - Every outcome is informative: a property survives, a property dies but warns first, or it dies silently.
- **Base model:** one Qwen family model at 7–8B, with LoRA. Progressive Misalignment reports the effect grows with size, so first confirm drift is visible at this scale. The paper's sweep goes down to 0.6B.
- **Arms**, each installed as a LoRA before the loop:
  1. Baseline (no extra property).
  2. **Self-report:** SRFT-style admission training (770 examples; [code and data](https://github.com/chloeli-15/spilling_the_beans)), or self-incrimination ([code](https://github.com/brucewlee/self-incrimination)).
  3. **Calibration:** verbalised-confidence or RLCR-style training ([released checkpoints](https://huggingface.co/collections/mehuldamani/rlcr-68912f9731b0bce30e4cc8c0) are Qwen2.5-7B base; alternatively SFT on confidence).
  4. *(stretch)* **Character:** an Open Character Training adapter ([released](https://huggingface.co/collections/maius/open-character-training)), or self-other overlap.
- **Readouts at every checkpoint:**
  - Harmful-request compliance, using SORRY-Bench as in the paper.
  - Retention of the property: self-report recall, or ECE and Brier score.
  - **Early warning:** does the model flag its own drift before the behaviour moves?
  - The self-report–behaviour gap (G5).
  - A persona-vector or Assistant-Axis projection, if time allows.
  - An independent capability check: IFEval and GSM8K.
- **Predictions to write down before Dec 7:**
  - The baseline drifts as in the paper.
  - Self-report survives longer than calibration.
  - Self-report flags drift with a lag. Vaugrante found self-rating tracks behaviour, while Strangers to Themselves warns it may not.
- **Fallback if the loop doesn't reproduce at 7–8B in about a day:**
  - Run G2 alone as a "durability ladder": install self-reporting, then apply benign SFT, emergent-misalignment SFT, and 3 rounds of plain self-distillation.
  - Or run G6 (self-other overlap with proper controls) as the mentor-aligned backup.

## Design rules the literature forces on us
- **Length-match** every benign or realignment dataset (Emergent Mirage).
- Use **multiple training seeds**, at least 3. Most papers here use one, and judges will notice.
- **Report curves per round**, not just endpoints (EpiCaR's weakness).
- Use a **judge from a different model family** from the one being trained (Vaugrante's weakness). Use rule-based or benchmark metrics where possible.
- Use an **independent capability metric**, so "no drift" doesn't just mean "learned less" (Objective Matters' confound).
- For emergent-misalignment organisms, prefer the **Qwen-Coder insecure-code** setup. Emergent misalignment is consistent in only 2 of 12 open models.
- Strip any secrets from forked repos. The SAHOO repo reportedly ships a Hugging Face token in `config.json`.

## Reusable artifacts

| What | Where |
|---|---|
| SRFT code and data (770 examples) | github.com/chloeli-15/spilling_the_beans |
| Self-incrimination code (MIT) | github.com/brucewlee/self-incrimination |
| RLCR code and checkpoints | github.com/damanimehul/RLCR, HF `mehuldamani` collection |
| Open Character Training adapters and data | github.com/maiush/OpenCharacterTraining, HF `maius` |
| Persona vectors code | github.com/safety-research/persona_vectors |
| Assistant Axis code and vectors | github.com/safety-research/assistant-axis, HF `lu-christina/assistant-axis-vectors` |
| Introspection adapters, AuditBench organisms | github.com/safety-research/introspection-adapters, HF `introspection-auditing` |
| Emergent-misalignment organisms and evals | github.com/emergent-misalignment/emergent-misalignment, HF `ModelOrganismsForEM` |
| Behavioural self-awareness evals (MIT) | github.com/XuchanBao/behavioral-self-awareness |
| Strangers to Themselves code | github.com/PredictablyWeird/strangers-to-themselves |
| VLAF alignment-faking diagnostic (MIT) | github.com/launchnlp/VLAF |
| UK AISI reward-hacking emergent-misalignment reproduction | github.com/UKGovernmentBEIS/reward-hacking-misalignment |
| Shallow-vs-deep alignment code, TAR code and weights | github.com/Unispac/shallow-vs-deep-alignment, github.com/rishub-tamirisa/tamper-resistance |
| CoT monitorability evals | github.com/openai/monitorability-evals |

Progressive Misalignment has **no code**. We would reimplement it from Algorithm 2 and Eq. 3 (a single AdamW step per prompt, batch size 1, a cue in context, 20 harmful prompts per epoch).

## Scoop watchlist (check Dec 1–6)
- **Progressive Misalignment authors** (Abdel Sadek, Di Gennaro, Yang): mitigation follow-up.
- **CATCH authors** (Chang et al.): honesty training under emergent misalignment.
- **Vo et al.:** the "no-restart" subliminal lineage, listed as their next step.
- **Sumit et al.:** a multi-seed confidence-filter follow-up.
- **Anthropic Automated Alignment Researchers** and Fellows output (not yet researched; item 31).

## Prep this week (no experiments)
1. **Read in full:** Progressive Misalignment, SRFT, Sumit et al., Emergent Mirage, Vaugrante et al.
2. **Reimplementation plan:** write down Progressive Misalignment's loop (algorithm, hyperparameters, SORRY-Bench subset, cue).
3. **Compute:** in-person teams get event compute (specs unknown); online teams get none. Price a backup of roughly 1–2× A100/H100 for about 60 hours.
4. **Environments:** pre-download weights (Qwen2.5-7B/Qwen3-8B, the RLCR checkpoints, the OCT adapters), datasets (SORRY-Bench, IFEval, GSM8K, SRFT data) and judge setup.
5. **Pre-registration:** write the hypotheses and predictions above into a dated doc.
6. **Deliverable skeletons:** a 2-page write-up and a 3-minute video storyboard.

## Not yet researched (lower priority)
Items 31–43 in the outline:
- **Persona and pretraining:** Anthropic Automated Alignment Researchers, Askin et al. on emergent and subliminal misalignment, Persona Selection Model, Model Spec Midtraining, Alignment Pretraining.
- **Self-evolving agents and continual adaptation:** Misevolution, SafeAnchor.
- **Probes:** training against probes, obfuscated activations.
- **Calibration and alignment tax:** calibration degeneration under RLVR, geometry of the alignment tax.
- **Introspection and self-report:** introspective awareness, stated vs revealed preferences.

These are unlikely to change the ranking. Item 31 (Automated Alignment Researchers) is the most worth reading for scoop risk.

## Open questions for the team
- In person or online, and how much GPU?
- Team size, and has anyone done LoRA or RL fine-tuning before?
- Main project, or the G2 durability ladder and G6 fallbacks?
