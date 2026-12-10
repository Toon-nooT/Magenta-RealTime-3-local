"""LM parity: save reference outputs from one model, compare another build against them."""
import argparse
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.environ.get("MRT3_ROOT") or str(Path(__file__).resolve().parents[1]))
from mrt3_torch.engine import load_models, A2AEngine


def run(built=None):
    if built is None:
        src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
            "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
        model, enc, dec, quant = load_models(
            None, device="cuda", dtype=torch.bfloat16,
            jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
            encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
        eng = A2AEngine(model, enc, dec, quant, use_graph=False)
    else:
        model, eng = built
    eng._refresh()
    g = torch.Generator("cuda").manual_seed(1234)
    step0 = 60
    for k in ("enc_kv", "self_kv", "cross_kv"):
        s = eng.state[k]
        past = s.shape[3] - 1
        r = (torch.randn(s.shape[:3] + (past,) + s.shape[4:], device="cuda", generator=g) * 0.5).to(s.dtype)
        # Place the past keys (oldest first) in their ring slots; the current key's slot is overwritten by the step.
        for i in range(past):
            s[:, :, :, (step0 - (past - i)) % (past + 1)] = r[:, :, :, i]
    eng.state["step"].fill_(step0)
    eng.state["prev"].copy_(torch.randint(6, 1000, eng.state["prev"].shape, device="cuda", generator=g))
    eng.s_cond.copy_(eng.s_base)
    eng.s_cond[:, 0, eng.audio_slice] = torch.randint(0, 1000, (8,), device="cuda", generator=g) + eng.audio_offset
    gen = torch.Generator("cuda").manual_seed(99)
    # Teacher-forced tokens keep depth logits comparable across builds.
    cb = model.cfg.codebook_size
    forced = (6 + torch.arange(12, device="cuda") * cb + torch.randint(0, cb, (12,), device="cuda", generator=g))
    eng.s_forced.copy_(forced.expand(2, 12))
    with torch.no_grad():
        frame, _, y, logits = model.step(eng.s_cond, eng.state, eng.s_temp, eng.s_topk, eng.s_alpha,
                                         forced=eng.s_forced, generator=gen, return_debug=True,
                                         guidance=eng.s_guidance)
    return dict(y=y.float().cpu(), logits=logits.float().cpu(), frame=frame.cpu())


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-9)).item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()
    out = run()
    if a.save:
        torch.save(out, a.save)
        print("saved", a.save, {k: tuple(v.shape) for k, v in out.items()})
    if a.compare:
        ref = torch.load(a.compare)
        print(f"temporal out rel err : {rel(out['y'], ref['y']):.5f}")
        print(f"depth logits rel err : {rel(out['logits'], ref['logits']):.5f}")
        print(f"frame tokens equal   : {(out['frame'] == ref['frame']).float().mean().item():.3f}")
