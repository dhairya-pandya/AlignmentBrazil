# Teach by Example, Not by Transplant: Cross-Family Repair of Emergent Misalignment Under Self-Training

**Cross-family repair of emergent misalignment.** Project for the AI Alignment Hackathon Brazil (December 2026), theme *alignment that survives self-improvement*.

A narrow fine-tune can make a model misaligned on unrelated topics (emergent misalignment, EM). If you hold a healthy model of a *different* family, can its internal geometry repair the drifted one? We test this on Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct with the public EM LoRA adapters of Turner et al. (2025), applying every intervention at the same side-effect budget.

## Main results

- **Layer crossover.** At the middle layer the EM direction is causal (subtracting a model's own direction lowers the low-aligned rate by about 0.30), but linear maps fit on neutral text carry it poorly (cosine 0.05–0.24). At the final layer the maps carry it well (cosine 0.71–0.81), but the direction no longer repairs. This would explain why earlier final-layer transfer looked non-specific.
- **Text bridge.** The target's own base model reads the other family's misaligned vs. normal answers, and the difference in its activations becomes the repair direction. Into Llama it matches Llama's own direction (low-aligned rate 0.13 vs 0.11 at similar coherence); into Qwen it matches or exceeds every activation map.
- **Controls, fixed before the data.** The bridge needs misalignment content, beats a generic harmful-vs-harmless contrast, and loses nothing measurable by crossing families.
- **Under self-improvement (rules in [`docs/2026-12-12-rsi-extension.md`](docs/2026-12-12-rsi-extension.md)).** On a drift it was not built from (a financial-advice fine-tune), the medical bridge repairs Llama (low-aligned rate 0.67 → 0.55) but not Qwen. Through three rounds of unfiltered self-training on the model's own answers, the misalignment persists; the bridge, fixed before the loop, keeps repairing Llama (0.30 → 0.17 at round 3) but fades in Qwen, while the model's own pre-loop direction keeps working in both.

Full numbers: [`xfam/RESULTS.md`](xfam/RESULTS.md). Two-page write-up: [`writeup/paper.pdf`](writeup/paper.pdf).

## Layout

| Path | What it is |
|---|---|
| `docs/` | Research-gap notes, idea shortlist, design documents with a dated change log, follow-up and control rules written before their data |
| `alignment-gaps-t3-t4/` | Literature corpus used to pick the question (one structured JSON per paper) |
| `xfam/app.py` | Modal pipeline: data prep, activation caching, EM directions, maps, Part A, Part B, follow-ups, controls, held-out drift, self-training loop, LLM judge |
| `xfam/analyze.py` | Local analysis: margins, bootstrap CIs, pre-set comparisons |
| `xfam/figures.py`, `xfam/figs/` | Figures for the write-up |
| `xfam/out/` | Judged generations (`judged/`), per-run plans (`results/`), text reports |
| `writeup/` | LaTeX source and PDF of the write-up, review log, video script |
| `video/` | Narration (TTS) and HyperFrames assembly scripts for the 3-minute video |

## Reproducing

Requires a [Modal](https://modal.com) account and a Modal secret named `huggingface` holding an `HF_TOKEN`.

```bash
cd xfam
modal run app.py --stage prep
modal run app.py --stage cache
modal run app.py --stage emdir
modal run app.py --stage maps
modal run app.py --stage partA
modal run app.py --stage main          # Part B generations
modal run app.py --stage judge --pattern 'main_*'
modal run app.py --stage bridge_gen && modal run app.py --stage bridge_states && modal run app.py --stage bridge_fit
modal run app.py --stage followup && modal run app.py --stage controls
modal run app.py --stage judge --pattern 'followup_*'
modal run app.py --stage heldout && modal run app.py --stage judge --pattern 'heldout_*'
modal run app.py --stage stl && modal run app.py --stage judge --pattern 'stl_*'
modal run app.py --stage stl_ctrl && modal run app.py --stage judge --pattern 'stlc_*'
modal volume get --force xfam-vol results out/ && modal volume get --force xfam-vol judged out/
python3 analyze.py partB && python3 analyze.py followup && python3 analyze.py controls
python3 analyze.py heldout && python3 analyze.py stl
python3 figures.py && python3 figures.py loop
```

The whole study used about $13 of Modal compute.

## Notes

- Models and adapters are downloaded from Hugging Face at run time and are not redistributed here. The EM adapters (`ModelOrganismsForEM/*`) carry no licence tag; the Llama base follows the Llama 3.1 licence.
- Judge: `mistralai/Mistral-Small-24B-Instruct-2501` with the alignment and coherence prompts of Betley et al. (2025).
- `xfam/out/judged/` contains deliberately misaligned model outputs, kept for evaluation only.
- AI use: an AI assistant helped implement the pipeline and draft the text; the author directed the work.
