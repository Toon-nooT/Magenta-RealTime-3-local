"""Decoder precision experiment: fp32/TF32 vs bf16/fp16 (time per streamed frame and SNR vs fp32 reference)."""
import copy
import os
import sys

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrt3_torch.spectrostream import load_spectrostream_decoder, codes_to_embeddings

NF = 60


def stream(dec, quant, codes, dtype):
    st = {}
    outs = []
    for t in range(NF):
        emb = codes_to_embeddings(codes[t:t + 1][None], quant).to(dtype)
        outs.append(dec.decode_streaming(emb, st).float())
    return torch.cat(outs, 1)


def graph_ms(dec, quant, codes, dtype):
    st = {}
    for t in range(3):
        dec.decode_streaming(codes_to_embeddings(codes[t:t + 1][None], quant).to(dtype), st)
    static = {k: v for k, v in st.items() if torch.is_tensor(v)}
    inp = codes[3:4][None].clone()

    def body():
        s = dict(static)
        s["_warm"] = 0
        o = dec.decode_streaming(codes_to_embeddings(inp, quant).to(dtype), s)
        for k, v in static.items():
            v.copy_(s[k])
        return o

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            body()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(50):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / 50


def main():
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    dec32, quant32 = load_spectrostream_decoder(f"{src}/checkpoints/mrt3_base.safetensors")
    dec32, quant32 = dec32.cuda().eval(), quant32.cuda()
    g = torch.Generator("cuda").manual_seed(0)
    codes = torch.randint(0, 1024, (NF, 12), device="cuda", generator=g)
    print("loaded", tuple(quant32.shape), flush=True)
    with torch.no_grad():
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        ref_keep = stream(dec32, quant32, codes, torch.float32)
        print(f"fp32/TF32 (engine default): {graph_ms(dec32, quant32, codes, torch.float32):.2f} ms", flush=True)
        for dt in (torch.bfloat16, torch.float16):
            d = copy.deepcopy(dec32)
            for p in d.w.values():
                p.data = p.data.to(dt)
            q = quant32.to(dt)
            out = stream(d, q, codes, dt)
            err = ((out - ref_keep).norm() / ref_keep.norm()).item()
            print(f"{dt}: {graph_ms(d, q, codes, dt):.2f} ms  rel err vs fp32 {err:.5f}", flush=True)


if __name__ == "__main__":
    main()
