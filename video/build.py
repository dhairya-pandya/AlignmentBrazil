"""Assemble slides + narration into an MP4.   python3 build.py stock   |   python3 build.py me"""
import json
import os
import subprocess
import sys

from segments import SEGMENTS

HERE = os.path.dirname(os.path.abspath(__file__))
PAD = 0.5  # seconds of silence after each segment


def dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", p],
                       capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


def main(tag):
    adir, tmp = os.path.join(HERE, "audio", tag), os.path.join("/tmp", f"xvoice_{tag}")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    parts, total = [], 0.0
    for i, (sid, _) in enumerate(SEGMENTS):
        wav = os.path.join(adir, f"{sid}.wav")
        d = dur(wav) + PAD
        clip = os.path.join(tmp, f"{i:02d}_{sid}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30",
                        "-i", os.path.join(HERE, "slides", f"{sid}.png"), "-i", wav,
                        "-filter_complex", f"[1:a]apad=pad_dur={PAD},aresample=48000[a];[0:v]scale=1920:1080,format=yuv420p,"
                                           f"fade=t=in:st=0:d=0.25[v]",
                        "-map", "[v]", "-map", "[a]", "-t", f"{d:.3f}", "-c:v", "libx264", "-preset", "medium",
                        "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-ac", "1", clip], check=True)
        parts.append(clip)
        total += d
        print(f"{sid:12s} {d:6.1f}s  (t={total:6.1f}s)")
    lst = os.path.join(tmp, "list.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    out = os.path.join(HERE, "out", f"video_{tag}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", out], check=True)
    print(f"wrote {out}  total {total:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stock")
