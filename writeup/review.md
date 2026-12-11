# Write-up review log (paper.tex → paper.pdf, 2 pages)

## Configuration used
- 2-page hackathon write-up, English only (no bilingual abstract), numbered references, LaTeX built with tectonic.
- Figures come from `xfam/figures.py`, which reads the judged data; every number below was checked against `xfam/RESULTS.md`, `xfam/out/followup_report.txt` and `xfam/out/controls_report.txt`.
- Mandatory statements are condensed to one paragraph (data/code, ethics, contributions, conflicts/funding, AI use).
- **Open placeholder:** the author name ("[Author name]").

## Claim–evidence map
| Claim | Evidence | Status |
|---|---|---|
| Maps carry truthfulness steering (ρ 0.83/0.82 Llama, 0.57/0.73 Qwen), refusal only 0.18 | Part A, `analyze.py partA`, Fig. 3 data | supported |
| The own direction repairs at the middle layer (−0.32, −0.30) but not at the final layer (−0.06, +0.03) | `figures.py` crossover output; Fig. 1 | supported |
| Map cosine 0.05–0.24 (middle) vs 0.71–0.81 (final) | partB plans | supported |
| This would explain Syed's null | Different models (1–3B) and EM dataset (insecure code); worded as a possible explanation | supported as hedged |
| Bridge matches the own direction in Llama (+0.58 vs +0.60) | followup report, Fig. 2 | supported |
| Bridge matches or exceeds every map in Qwen (+0.12 vs +0.10) | CIs overlap; worded as "matches or exceeds" | supported as hedged |
| Bridge needs EM content, beats a harm contrast, no cost across families | controls report, Table 1, rules fixed beforehand | supported |
| Financial donor transfers as well as medical | L 0.21 vs 0.24, Q 0.09 vs 0.10 | supported |
| No prior matched-budget map comparison on EM | absence claim; worded as "we found no work (search of 10 Dec 2026)" | search-bounded |
| All citations | Titles, authors and IDs checked against arXiv abstract pages on 11 Dec 2026 | verified |

## Adversarial self-review (five dimensions)
- **Contribution:** a layer crossover that offers an explanation for a published null result, plus a map-free repair method with pre-set controls. The risk that the bridge is "just a generic contrast" is answered by Table 1.
- **Clarity:** one message per paragraph; terms (own direction, S1, κ0, bridge) are defined before use.
- **Experimental strength:** 400 judged answers per condition, matched side-effect budget, two random directions per target. Weak spots, stated in the limitations: one judge, two families, 300-token answers.
- **Evaluation completeness:** the primary metric is reported as uninterpretable, with the reason; S1 was added before any repair data. The one-sided coherence rule was decided after seeing data and is logged.
- **Method soundness:** no follow-up direction was sign-corrected using the own direction (checked in `bridge_fit`). The example answer pair is labelled as selected.

## Remaining
- Replace "[Author name]".
- Optional: a second judge prompt on 40 answers and a hand check of 10 (planned but not run). The limitations say the judge is only partly calibrated.
