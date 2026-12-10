"""Optional NVFP4 (torchao, torch._scaled_mm) replacement of the fused LM projection weights."""
import torch
import torch.nn as nn

from .mrt3 import Attention, Dense

_ATTN_BUFFERS = ("qkv_w", "q_w", "kv_w", "o_w")


def _make_config():
    from torchao.prototype.mx_formats.inference_workflow import NVFP4DynamicActivationNVFP4WeightConfig
    return NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False)


def _quantize(w, cfg):
    from torchao.quantization import quantize_
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    lin.weight.data.copy_(w)
    quantize_(lin, cfg)
    return lin.weight.detach()


@torch.no_grad()
def quantize_fp8(model, groups=("temporal", "depth", "encoder")):
    """Per-output-channel e4m3 weights; scales live next to each weight as `<name>_s`. Returns tensors converted."""
    layers = {"encoder": model.encoder_layers, "temporal": model.temporal_layers, "depth": model.depth_layers}

    def conv(w):
        s = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        return (w.float() / s).to(torch.float8_e4m3fn).contiguous(), s.t().contiguous().to(w.dtype)

    n = 0
    for g in groups:
        for blk in layers[g]:
            for m in blk.modules():
                if isinstance(m, Dense):
                    m.w, m.w_s = conv(m.w)
                    n += 1
                elif isinstance(m, Attention):
                    for name in _ATTN_BUFFERS:
                        if hasattr(m, name):
                            w, s = conv(getattr(m, name))
                            setattr(m, name, w)
                            setattr(m, name + "_s", s)
                            n += 1
    torch.cuda.empty_cache()
    return n


@torch.no_grad()
def quantize_nvfp4(model, groups=("temporal", "depth", "encoder")):
    """Quantize projection weights in the named layer groups; returns the number of tensors converted."""
    cfg = _make_config()
    layers = {"encoder": model.encoder_layers, "temporal": model.temporal_layers, "depth": model.depth_layers}
    n = 0
    for g in groups:
        for blk in layers[g]:
            for m in blk.modules():
                if isinstance(m, Dense):
                    m.w = _quantize(m.w, cfg)
                    n += 1
                elif isinstance(m, Attention):
                    for name in _ATTN_BUFFERS:
                        if hasattr(m, name):
                            setattr(m, name, _quantize(getattr(m, name), cfg))
                            n += 1
    torch.cuda.empty_cache()
    return n
