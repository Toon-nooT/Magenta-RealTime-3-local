"""File-based smoke test: WAV/m4a in, accompaniment WAV out. No Gradio, no browser.

Run from the repo root after dot-sourcing scripts/env.ps1.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mrt3_torch.engine import A2AEngine, load_models, FRAME, SAMPLE_RATE, OUTPUT_DELAY_FRAMES

# Extra silent frames fed after the input so the tail of the input can come out.
TAIL_FRAMES = 2 * OUTPUT_DELAY_FRAMES + 4


def decode(path, seconds):
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(ROOT, "static", "demo", "demo1.m4a"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out.wav"))
    ap.add_argument("--seconds", type=float, default=None, help="limit input length (default: whole file)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant)
    eng.capture()
    eng.reset()
    eng.set_controls(seed=args.seed)
    print(f"[smoke] engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

    x = decode(args.input, args.seconds)
    n_in = len(x)
    n_blocks = -(-n_in // FRAME) + TAIL_FRAMES + OUTPUT_DELAY_FRAMES
    x = np.concatenate([x, np.zeros((n_blocks * FRAME - n_in, 2), np.float32)])
    print(f"[smoke] input {n_in / SAMPLE_RATE:.2f}s, feeding {n_blocks} frames", flush=True)

    blocks, ms = [], []
    t_run = time.perf_counter()
    with torch.no_grad():
        for i in range(n_blocks):
            t = time.perf_counter()
            blocks.append(eng.process(x[i * FRAME:(i + 1) * FRAME]))
            ms.append((time.perf_counter() - t) * 1000.0)
            if i % 250 == 0:
                print(f"[smoke] frame {i}/{n_blocks}", flush=True)
    wall = time.perf_counter() - t_run

    # The first OUTPUT_DELAY_FRAMES blocks are pipeline fill, not audio for the input start.
    out = np.concatenate(blocks)[OUTPUT_DELAY_FRAMES * FRAME:OUTPUT_DELAY_FRAMES * FRAME + n_in]
    if not np.isfinite(out).all():
        raise SystemExit("[smoke] FAIL: non-finite samples in output")

    rms_in = float(np.sqrt(np.mean(x[:n_in] ** 2)))
    rms_out = float(np.sqrt(np.mean(out ** 2)))
    peak_out = float(np.max(np.abs(out)))
    a = x[:n_in].mean(axis=1)
    b = out.mean(axis=1)
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    ms = np.asarray(ms[TAIL_FRAMES // 2:])  # skip warm-up frames
    p50, p95 = np.percentile(ms, 50), np.percentile(ms, 95)
    print(f"[smoke] frame time p50 {p50:.1f} ms, p95 {p95:.1f} ms (budget {FRAME / SAMPLE_RATE * 1000:.0f} ms)")
    print(f"[smoke] generated fps {len(blocks) / wall:.1f} over {wall:.1f}s wall")
    print(f"[smoke] rms in {rms_in:.4f} out {rms_out:.4f} peak out {peak_out:.3f}")
    print(f"[smoke] mono correlation in/out at lag 0: {corr:.3f} (near 1.0 would mean a copy)")

    sf.write(args.out, np.clip(out, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    info = sf.info(args.out)
    print(f"[smoke] wrote {args.out}: {info.samplerate} Hz, {info.channels} ch, {info.duration:.2f}s")

    if rms_out <= 0.01:
        raise SystemExit("[smoke] FAIL: output is silent (RMS <= 0.01)")
    print("[smoke] PASS (format/length/non-silence). A listening check is still needed.")


if __name__ == "__main__":
    main()
