"""Microbench: bf16 F.linear (M=2) vs fp8 rowwise torch._scaled_mm (M padded to 16), CUDA-event timing."""
import torch

dev = "cuda"
FP8 = torch.float8_e4m3fn
one = torch.ones((), device=dev, dtype=torch.float32)
shapes = {"qkv 3072->9216": (9216, 3072), "o 3072->3072": (3072, 3072), "up 3072->16384": (16384, 3072), "down 8192->3072": (3072, 8192)}


def timeit(fn, n=200):
    g = torch.cuda.CUDAGraph()
    fn(); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); g.replay(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n * 1000  # us


def quant_w(w):
    amax = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    sc = amax / 448.0
    return (w.float() / sc).to(FP8).contiguous(), sc.t().contiguous().float()  # (out,in) fp8, (1,out) scale


def quant_x(x):
    amax = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    sc = amax / 448.0
    return (x.float() / sc).to(FP8), sc.float()


for name, (o, i) in shapes.items():
    # Each variant gets enough distinct weights that L2 cannot hold them.
    nw = 8
    ws = [torch.randn(o, i, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(nw)]
    q = [quant_w(w) for w in ws]
    x = torch.randn(2, i, device=dev, dtype=torch.bfloat16)
    xp = torch.zeros(16, i, device=dev, dtype=torch.bfloat16)
    xp[:2] = x
    k = [0]

    def bf16():
        k[0] = (k[0] + 1) % nw
        return torch.nn.functional.linear(x, ws[k[0]])

    def fp8():
        k[0] = (k[0] + 1) % nw
        wq, ws_ = q[k[0]]
        xq, xs = quant_x(xp)
        y = torch._scaled_mm(xq, wq.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
        return (y * xs * ws_).to(torch.bfloat16)

    ref = torch.nn.functional.linear(x, ws[0]).float()
    k[0] = nw - 1
    out = fp8()[:2].float()
    rel = ((out - ref).norm() / ref.norm()).item()
    k[0] = 0
    tb = timeit(bf16)
    k[0] = 0
    tf = timeit(fp8)
    gb = o * i * 2 / (tb * 1e-6) / 1e9
    print(f"{name:18s} bf16 {tb:7.1f} us ({gb:5.0f} GB/s)  fp8 {tf:7.1f} us  rel_err {rel:.4f}")
    del ws, q
