"""CUDA-event timing of the captured encoder / LM / decoder graphs."""
import os
import sys

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrt3_torch.engine import A2AEngine, load_models


def time_graph(g, n=50):
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def main():
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant)
    eng.capture()
    print(f"encoder graph : {time_graph(eng.enc_graph):.2f} ms")
    print(f"LM graph      : {time_graph(eng.graph):.2f} ms")
    print(f"decoder graph : {time_graph(eng.dec_graph):.2f} ms")


if __name__ == "__main__":
    main()
