# Submission form text (agencyhackathon.com, online track)

**Title**
Teach by Example, Not by Transplant: Cross-Family EM Repair Under Self-Training
(form limit is 80 characters; the paper keeps the full title)

**Track**
Track 5: Shared representation

**GitHub repository**
https://github.com/dhairya-pandya/AlignmentBrazil

**Description**
Fine-tune a model on something narrow, like bad medical advice, and it can start misbehaving everywhere. This is emergent misalignment (EM), and a self-improving model could drift the same way. I wanted to know whether a healthy model from a different family can help repair it.

I tested this between Llama-3.1-8B and Qwen2.5-7B, using released EM adapters and an open 24B judge. Every steering method got the same side-effect budget. The usual approach, a linear map between the two models' activations, did not work well. At the middle layer, where the EM direction is causal, maps fit on neutral text mostly lose it: in Llama the ridge map still leaves 37% of answers misaligned, against 11% with the model's own direction. At the final layer the maps carry the direction well (cosine up to 0.81), but subtracting it there no longer repairs anything. That may explain an earlier null result.

So I tried skipping the maps. In what I call the text bridge, the drifted model's own base version reads misaligned and normal answers written by the other family, and the difference in its activations is the repair direction. This brings Llama down to 13% misaligned, about as good as its own direction. In Qwen it matches or beats the best map (24% vs 26%). Pre-registered controls show that the bridge needs misaligned content, does better than a generic harmful-versus-harmless contrast, and loses nothing measurable by crossing families.

I also checked whether the repair lasts, again with the rules written down before the data. On a financial-advice drift that the bridge was not built from, it still repairs Llama (67% to 55%) but not Qwen. Then I had the drifted models train on their own unchecked answers for three rounds. The misalignment persisted, while healthy models put through the same loop stayed at zero. The bridge kept repairing Llama (30% to 17% at round three) but faded in Qwen. Each model's own direction, saved before the loop, kept working in both.

This is only two model families, with one seed per round. Next I want to try more families, rounds and seeds, and repair directions that update as the model changes.

**Files**
- Video: video/out/videe.mp4 (2:58, narration cloned from a 16 s sample of the author's own recorded voice)
- Write-up: writeup/paper.pdf
