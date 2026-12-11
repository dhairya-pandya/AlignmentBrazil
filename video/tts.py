"""Narration with Chatterbox (Resemble AI, MIT) on Modal.

    modal run tts.py                                      # stock voice, writes audio/stock/*.wav
    modal run tts.py --sample voice/sample.wav --tag me   # cloned from your sample, writes audio/me/*.wav

For fluent, continuous speech each segment is generated in chunks of up to two sentences (not one sentence at
a time), leading and trailing silence is trimmed, and chunks are joined with a short breath-length pause.
Every chunk is transcribed with Whisper and regenerated with a new seed if words are dropped or garbled.

The sample is converted locally to 24 kHz mono WAV and sent as bytes; nothing is stored on Modal.
Chatterbox adds an inaudible Perth watermark to every output.
"""
import io
import json
import os
import re
import subprocess

import modal

from segments import SEGMENTS

app = modal.App("xvoice")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("chatterbox-tts==0.1.7")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_python_source("segments")
)
cache = modal.Volume.from_name("xvoice-cache", create_if_missing=True)

MAX_CHARS = 240     # chunk length; Chatterbox degrades on much longer inputs
BREATH = (0.12, 0.34)  # uneven pause between chunks inside a segment, seconds
PAUSE = (0.45, 0.65)   # pause at an explicit "[pause]" marker, seconds
FILLERS = {"um", "uh", "hmm"}
MAX_TRIES = 4
WER_OK = 0.12


def chunks(text, max_chars=MAX_CHARS):
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def words(t):  # fillers are ignored: ASR usually drops them
    t = t.lower().replace("-", " ")
    return [w for w in re.sub(r"[^a-z0-9' ]", " ", t).split() if w not in FILLERS]


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


@app.function(image=image, gpu="L4", timeout=2400, volumes={"/cache": cache})
def narrate(segments, sample_wav: bytes | None, exaggeration: float = 0.5, cfg_weight: float = 0.35,
            temperature: float = 0.7, seed: int = 0):
    import inspect
    import tempfile

    import numpy as np
    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS
    from transformers import pipeline

    os.environ["HF_HOME"] = "/cache/hf"
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = model.sr
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device="cuda")
    prompt = None
    if sample_wav:
        prompt = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        open(prompt, "wb").write(sample_wav)
    kw = dict(audio_prompt_path=prompt, exaggeration=exaggeration, cfg_weight=cfg_weight)
    if "temperature" in inspect.signature(model.generate).parameters:
        kw["temperature"] = temperature

    def trim(w):  # w: 1D numpy; cut silence at both ends, keep 50 ms margin, 10 ms fades
        hop = int(0.02 * sr)
        n = len(w) // hop
        rms = np.sqrt((w[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
        db = 20 * np.log10(rms / (rms.max() + 1e-12))
        on = np.where(db > -38)[0]
        if len(on) == 0:
            return w
        a = max(0, on[0] * hop - int(0.05 * sr))
        b = min(len(w), (on[-1] + 1) * hop + int(0.05 * sr))
        w = w[a:b].copy()
        f = int(0.01 * sr)
        w[:f] *= np.linspace(0, 1, f)
        w[-f:] *= np.linspace(1, 0, f)
        return w

    rng = np.random.default_rng(seed)
    out, log = {}, []
    for sid, text in segments:
        pieces, plan = [], []
        for part in text.split("[pause]"):
            cs = chunks(part.strip())
            plan += [(c, i == len(cs) - 1) for i, c in enumerate(cs)]
        for k, (c, before_pause) in enumerate(plan):
            best = None
            for t in range(MAX_TRIES):
                torch.manual_seed(seed + 1000 * t + k)
                w = trim(model.generate(c, **kw).squeeze(0).cpu().numpy())
                w16 = ta.functional.resample(torch.from_numpy(w), sr, 16000).numpy()
                hyp = asr({"raw": w16, "sampling_rate": 16000})["text"]
                e = wer(c, hyp)
                if best is None or e < best[0]:
                    best = (e, w, hyp, t)
                if e <= WER_OK:
                    break
            e, w, hyp, t = best
            log.append({"seg": sid, "chunk": k, "tries": t + 1, "wer": round(e, 3), "text": c, "heard": hyp.strip()})
            print(f"{sid}[{k}] tries={t + 1} wer={e:.2f}", flush=True)
            gap = rng.uniform(*(PAUSE if before_pause else BREATH))
            pieces += [w, np.zeros(int(gap * sr), dtype=w.dtype)]
        seg = np.concatenate(pieces[:-1])
        buf = io.BytesIO()
        ta.save(buf, torch.from_numpy(seg).unsqueeze(0), sr, format="wav")
        out[sid] = buf.getvalue()
    cache.commit()
    return out, log


@app.local_entrypoint()
def main(sample: str = "", tag: str = "stock", exaggeration: float = 0.55, cfg_weight: float = 0.35,
         temperature: float = 0.8, only: str = ""):
    here = os.path.dirname(os.path.abspath(__file__))
    sample_wav = None
    if sample:
        conv = os.path.join("/tmp", "xvoice_sample.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", sample, "-ac", "1", "-ar", "24000", conv], check=True)
        sample_wav = open(conv, "rb").read()
    segs = [s for s in SEGMENTS if not only or s[0] in only.split(",")]
    res, log = narrate.remote(segs, sample_wav, exaggeration, cfg_weight, temperature)
    d = os.path.join(here, "audio", tag)
    os.makedirs(d, exist_ok=True)
    for sid, b in res.items():
        open(os.path.join(d, f"{sid}.wav"), "wb").write(b)
    json.dump(log, open(os.path.join(d, "asr_check.json"), "w"), indent=1)
    print("wrote", d, sorted(res))
