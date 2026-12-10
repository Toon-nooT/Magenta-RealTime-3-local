"""CUDA-event timing of LM sections, each captured as its own CUDA graph (CUPTI is unavailable here)."""
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrt3_torch.engine import load_models, A2AEngine
from mrt3_torch.mrt3 import rope_full, rope_tables

WARM, N = 10, 100


def graph_time(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(WARM):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(N):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[N // 2], ts[int(N * 0.95)]


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    src = snapshot_download("google/magenta-realtime-3", allow_patterns=[
        "checkpoints/mrt3_base.safetensors", "resources/spectrostream/encoder.safetensors", "resources/musiccoca/*"])
    model, enc, dec, quant = load_models(
        None, device="cuda", dtype=torch.bfloat16,
        jax_checkpoint=f"{src}/checkpoints/mrt3_base.safetensors",
        encoder_path=f"{src}/resources/spectrostream/encoder.safetensors")
    eng = A2AEngine(model, enc, dec, quant, use_graph=False)
    eng._refresh()
    eng.s_cond.copy_(eng.s_base)
    eng.state["step"].fill_(60)
    cfg = model.cfg
    nq = cfg.num_codebooks

    with torch.no_grad():
        y = model.temporal_step(eng.s_cond, eng.state, eng.s_alpha)
        h = model.depth_input_adapter(y)
        kv = torch.zeros(cfg.depth_layers, 2, 2, nq, cfg.depth_heads, cfg.head_dim, device="cuda", dtype=y.dtype)
        pos = torch.arange(nq, device="cuda").reshape(1, nq).expand(2, nq)
        sc = rope_full(*rope_tables(pos, cfg.head_dim, cfg.rope_max_wavelength, y.dtype))
        ar = torch.arange(nq, device="cuda")
        valid_rows = (ar[None, :] <= ar[:, None]).reshape(nq, 1, 1, 1, nq)

        def enc_only():
            x = model.embed_conditioning(eng.s_cond).to(y.dtype)
            valid = torch.ones(2, cfg.past_horizon + 1, dtype=torch.bool, device="cuda")
            slot = (eng.state["step"] % (cfg.past_horizon + 1)).reshape(1)
            rs = rope_full(*rope_tables(eng.state["step"].reshape(1, 1).expand(2, 1), cfg.head_dim,
                                        cfg.rope_max_wavelength, torch.float32))
            for i, blk in enumerate(model.encoder_layers):
                x = model._cached_self(blk.self_attention, x, eng.state["enc_kv"][i], rs, valid, slot)
                x = blk.ffn(x)
            return x

        rows = [
            ("encoder stack (10 layers)", enc_only),
            ("temporal_step (enc 10 + temporal 10)", lambda: model.temporal_step(eng.s_cond, eng.state, eng.s_alpha)),
            ("one depth_logits_step (6 layers + logits)", lambda: model.depth_logits_step(h, kv, 6, sc, valid_rows)),
            ("sample_frame (12 depth steps + sampling)", lambda: model.sample_frame(
                y, eng.s_temp, eng.s_topk, eng.s_forced, guidance=eng.s_guidance)),
            ("full step() incl. state update", eng._body),
        ]
        for name, fn in rows:
            p50, p95 = graph_time(fn)
            print(f"{name:45s} p50 {p50:7.2f} ms  p95 {p95:7.2f} ms", flush=True)


if __name__ == "__main__":
    main()
