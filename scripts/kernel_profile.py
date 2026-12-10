"""Kernel-level breakdown of one replay of the captured LM graph."""
import os
import sys

import torch
from huggingface_hub import snapshot_download
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrt3_torch.engine import A2AEngine, load_models


def main():
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant)
    eng.capture()
    for _ in range(5):
        eng.graph.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            eng.graph.replay()
        torch.cuda.synchronize()
    rows = {}
    total_n = 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            t, n = rows.get(e.name, (0.0, 0))
            rows[e.name] = (t + e.device_time, n + 1)
            total_n += 1
    tot = sum(t for t, _ in rows.values()) / 10 / 1000
    print(f"kernels/replay {total_n / 10:.0f}, summed kernel time {tot:.2f} ms")
    for name, (t, n) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"{t / 10 / 1000:7.2f} ms {n / 10:7.0f}x  {name[:110]}")


if __name__ == "__main__":
    main()
