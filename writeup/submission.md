# Submission form text (agencyhackathon.com, online track)

**Title**
Teach by Example, Not by Transplant: Cross-Family EM Repair Under Self-Training
(form limit is 80 characters; the paper keeps the full title)

**Track**
Track 5: Shared representation

**GitHub repository**
https://github.com/dhairya-pandya/AlignmentBrazil

**Description**
A narrow fine-tune can push a model into emergent misalignment (EM), where it starts misbehaving everywhere, and a self-improving model could drift the same way. If there is no clean copy of the drifted model, can a healthy model from another family repair it? I tested this with Llama-3.1-8B and Qwen2.5-7B, using released EM adapters and an open 24B judge, with every steering method held to the same side-effect budget. Linear activation maps fit on neutral text do poorly at the middle layer, which is where the EM direction is causal. In Llama, the ridge map leaves 0.37 of answers misaligned, against 0.11 with the target's own direction. At the final layer the maps carry the direction faithfully (cosine 0.81), but subtracting it there no longer repairs anything, which may explain an earlier null result. I then tried a method with no map at all, which I call the text bridge: the target's own base model reads the other family's misaligned and normal answers, and the difference in its activations becomes the repair direction. In Llama it does about as well as the target's own direction (0.13 vs 0.11), and in Qwen it matches or beats the best map (0.24 vs 0.26). Pre-registered controls show that it needs misaligned content, that it beats a generic harmful-versus-harmless contrast, and that it works as well across families as within one.

I then tested the repair against two things self-improvement does, with the rules written down before the data. On a drift it was never built from (a financial-advice fine-tune), the medical bridge still repairs Llama (0.67 to 0.55 misaligned) but not Qwen. In a self-training loop where the drifted model trains on its own unchecked answers for three rounds, the misalignment persists (a healthy model in the same loop stays at zero), the bridge keeps repairing Llama (0.30 to 0.17 at round three) and fades in Qwen, while the model's own direction, recorded before the loop, keeps working in both. Next I want to try more model families, more rounds and seeds, and repair directions that update as the model changes.

**Files**
- Video: video/out/video_me_v3.mp4 (2:58, narration cloned from a 16 s sample of the author's own recorded voice)
- Write-up: writeup/paper.pdf
