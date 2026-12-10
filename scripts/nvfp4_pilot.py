"""Pilot: NVFP4 projections in the MRT3 LM; LM graph time and teacher-forced parity per layer group."""
import argparse
import os
import sys

import torch
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from graph_timing import time_graph
from lm_parity import rel, run
from mrt3_torch.engine import A2AEngine, load_models
from mrt3_torch.quant import quantize_nvfp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="temporal,depth,encoder")
    ap.add_argument("--ref", default=os.path.join(os.environ["TEMP"], "lm_ref.pt"))
    a = ap.parse_args()
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant)
    eng.capture()
    print(f"bf16 LM graph : {time_graph(eng.graph):.2f} ms", flush=True)
    n = quantize_nvfp4(model, tuple(a.groups.split(",")))
    print(f"quantized {n} tensors ({a.groups})", flush=True)
    eng.capture()
    print(f"NVFP4 LM graph: {time_graph(eng.graph):.2f} ms", flush=True)
    out = run((model, eng))
    ref = torch.load(a.ref)
    print(f"temporal out rel err : {rel(out['y'], ref['y']):.5f}")
    print(f"depth logits rel err : {rel(out['logits'], ref['logits']):.5f}")
    print(f"frame tokens equal   : {(out['frame'] == ref['frame']).float().mean().item():.3f}")


if __name__ == "__main__":
    main()
