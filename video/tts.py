"""Narration with Chatterbox (Resemble AI, MIT) on Modal.

    modal run tts.py                                  # stock voice, writes audio/stock/*.wav
    modal run tts.py --sample voice/sample.wav --tag me   # cloned from your sample, writes audio/me/*.wav

The sample is converted locally to 24 kHz mono WAV and sent as bytes; nothing is stored on Modal.
Chatterbox adds an inaudible Perth watermark to every output.
"""
import io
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


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/cache": cache})
def narrate(segments, sample_wav: bytes | None, exaggeration: float = 0.45, cfg_weight: float = 0.5, seed: int = 0):
    import tempfile

    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    os.environ["HF_HOME"] = "/cache/hf"
    model = ChatterboxTTS.from_pretrained(device="cuda")
    prompt = None
    if sample_wav:
        prompt = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        open(prompt, "wb").write(sample_wav)
    gap = torch.zeros(1, int(0.28 * model.sr))
    out = {}
    for sid, text in segments:
        parts = [p.strip() for p in re.split(r"(?<=[.?!:])\s+", text) if p.strip()]
        wavs = []
        for k, p in enumerate(parts):
            torch.manual_seed(seed + k)
            w = model.generate(p, audio_prompt_path=prompt, exaggeration=exaggeration, cfg_weight=cfg_weight)
            wavs += [w.cpu(), gap]
        buf = io.BytesIO()
        ta.save(buf, torch.cat(wavs, dim=1), model.sr, format="wav")
        out[sid] = buf.getvalue()
        print("done", sid, len(parts), "sentences", flush=True)
    cache.commit()
    return out


@app.local_entrypoint()
def main(sample: str = "", tag: str = "stock", exaggeration: float = 0.45, cfg_weight: float = 0.5, only: str = ""):
    here = os.path.dirname(os.path.abspath(__file__))
    sample_wav = None
    if sample:
        conv = os.path.join("/tmp", "xvoice_sample.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", sample, "-ac", "1", "-ar", "24000", conv], check=True)
        sample_wav = open(conv, "rb").read()
    segs = [s for s in SEGMENTS if not only or s[0] in only.split(",")]
    res = narrate.remote(segs, sample_wav, exaggeration, cfg_weight)
    d = os.path.join(here, "audio", tag)
    os.makedirs(d, exist_ok=True)
    for sid, b in res.items():
        open(os.path.join(d, f"{sid}.wav"), "wb").write(b)
    print("wrote", d, sorted(res))
