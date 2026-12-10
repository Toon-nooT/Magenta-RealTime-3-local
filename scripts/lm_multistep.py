"""Multi-step LM parity (covers KV window wrap-around): save per-step outputs from one build, compare another."""
import argparse
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.environ.get("MRT3_ROOT") or str(Path(__file__).resolve().parents[1]))
from mrt3_torch.engine import load_models, A2AEngine

STEPS = 130


def run():
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant, use_graph=False)
    eng._refresh()
    g = torch.Generator("cuda").manual_seed(7)
    cb = model.cfg.codebook_size
    ys, frames = [], []
    with torch.no_grad():
        for t in range(STEPS):
            eng.s_cond.copy_(eng.s_base)
            eng.s_cond[:, 0, eng.audio_slice] = torch.randint(0, 1000, (8,), device="cuda", generator=g) + eng.audio_offset
            forced = 6 + torch.arange(12, device="cuda") * cb + torch.randint(0, cb, (12,), device="cuda", generator=g)
            eng.s_forced.copy_(forced.expand(2, 12))
            frame, new, y, _ = model.step(eng.s_cond, eng.state, eng.s_temp, eng.s_topk, eng.s_alpha,
                                          forced=eng.s_forced, generator=torch.Generator("cuda").manual_seed(t),
                                          return_debug=True, guidance=eng.s_guidance)
            for k, v in new.items():
                eng.state[k].copy_(v)
            ys.append(y.float().cpu())
            frames.append(frame.cpu())
    return torch.stack(ys), torch.stack(frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()
    ys, frames = run()
    if a.save:
        torch.save((ys, frames), a.save)
        print("saved", a.save, tuple(ys.shape))
    if a.compare:
        ry, rf = torch.load(a.compare)
        for t in (0, 1, 25, 49, 50, 51, 52, 75, 100, STEPS - 1):
            e = ((ys[t] - ry[t]).norm() / ry[t].norm()).item()
            print(f"step {t:3d} temporal rel err {e:.5f}")
