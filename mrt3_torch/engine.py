import os

import numpy as np
import torch

from .mrt3 import (MRT3Config, MRT3Depthformer, ROLE_NAMES, SILENT_SPECTROSTREAM_TOKENS,
                   build_conditioning, fuse_projections, load_jax_checkpoint)
from .spectrostream import load_spectrostream_decoder, codes_to_embeddings
from .spectrostream_encoder import load_spectrostream_encoder, rvq_encode

FRAME = 1920
SAMPLE_RATE = 48000
ENCODER_WINDOW = 12
OUTPUT_GAIN = 0.5
OUTPUT_DELAY_FRAMES = 2
SERIAL = bool(os.environ.get("MRT3_SERIAL"))  # run codec graphs in-line: no extra input/output latency


def load_models(model_dir, device="cuda", dtype=torch.bfloat16, jax_checkpoint=None, encoder_path=None):
    model = MRT3Depthformer().eval()
    if jax_checkpoint is not None:
        load_jax_checkpoint(model, jax_checkpoint, dtype=dtype)
        codec, enc_path, enc_prefix = jax_checkpoint, encoder_path, "params/encoder/"
    else:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(f"{model_dir}/mrt3_base.safetensors"), strict=False)
        codec = enc_path = f"{model_dir}/spectrostream.safetensors"
        enc_prefix = "params/soundstream/encoder/"
    model.to(device=device, dtype=dtype)
    fuse_projections(model)
    fp8 = os.environ.get("MRT3_FP8", "temporal,depth,encoder")  # "0" or empty keeps bf16
    if fp8 not in ("", "0"):
        from .quant import quantize_fp8
        quantize_fp8(model, tuple(fp8.split(",")))
    enc = load_spectrostream_encoder(enc_path, prefix=enc_prefix).eval().to(device)
    dec, quant = load_spectrostream_decoder(codec)
    dec = dec.eval().to(device)
    if os.environ.get("MRT3_CODEC_DTYPE", "bf16") == "bf16":
        for p in dec.w.values():
            p.data = p.data.to(torch.bfloat16)
    return model, enc, dec, quant.to(device)


DEFAULT_CONTROLS = dict(
    style=None, live_style=None, role=None, mirror_obeys_role=False,
    cfg_musiccoca=1.4, cfg_audio=0.6, cfg_role=3.6,
    temperature=1.0, top_k=30, dad_alpha=1.0,
    logit_guidance=True, coarse_style=-0.7, fine_style=-0.7, cutoff=3.0,
    forced_silence_frames=0, force_silence=False, seed=None,
)


class A2AEngine:
    def __init__(self, model, encoder, decoder, quant, use_graph=True):
        self.model, self.enc, self.dec, self.quant = model, encoder, decoder, quant
        self.dec_quant = quant.to(next(iter(decoder.w.values())).dtype)
        self.cfg: MRT3Config = model.cfg
        self.device = model.embedding.device
        self.dtype = model.embedding.dtype
        self.use_graph = use_graph and self.device.type == "cuda"
        d = self.device
        B = 2
        self.s_cond = torch.zeros(B, 1, self.cfg.cond_channels, dtype=torch.long, device=d)
        self.s_temp = torch.ones(1, device=d)
        self.s_topk = torch.full((1,), 30, dtype=torch.long, device=d)
        self.s_alpha = torch.ones(1, device=d)
        self.s_guidance = torch.tensor([-0.7, -0.7, 3.0], device=d)
        self.s_forced = torch.full((B, self.cfg.num_codebooks), -1, dtype=torch.long, device=d)
        self.s_frame = torch.zeros(B, 1, self.cfg.num_codebooks, dtype=torch.long, device=d)
        self.state = self.model.init_state(B, d, self.dtype)
        q = self.cfg.num_codebooks
        self.silence = (torch.tensor(SILENT_SPECTROSTREAM_TOKENS[:q], device=d)
                        + torch.arange(q, device=d) * self.cfg.codebook_size
                        + self.cfg.num_reserved_tokens).reshape(1, q).expand(B, q)
        self.graph = None
        self.enc_graph = None
        self.dec_graph = None
        start = self.cfg.musiccoca_levels
        for spec in self.cfg.regular:
            if spec.key == "input_soundstream_tokens":
                self.audio_slice = slice(start, start + spec.channels)
                self.audio_offset = spec.offset
                self.audio_channels = spec.channels
                break
            start += spec.channels
        self.s_base = torch.zeros_like(self.s_cond)
        self.dirty = True
        self.controls = dict(DEFAULT_CONTROLS)
        self.reset()

    def _body(self):
        frame, new = self.model.step(self.s_cond, self.state, self.s_temp, self.s_topk, self.s_alpha,
                                     forced=self.s_forced, guidance=self.s_guidance)
        for k in ("prev", "step"):
            self.state[k].copy_(new[k])
        self.s_frame.copy_(frame)

    @torch.no_grad()
    def _enc_body(self):
        self.enc_out.copy_(rvq_encode(self.enc.forward_features(self.enc_in), self.quant, 8)[0, -2])

    @torch.no_grad()
    def _dec_body(self):
        st = dict(self.dec_static)
        st["_warm"] = 0
        audio = self.dec.decode_streaming(codes_to_embeddings(self.dec_in, self.dec_quant), st)
        for k, v in self.dec_static.items():
            v.copy_(st[k])
        self.dec_out.copy_(audio)

    @torch.no_grad()
    def capture(self):
        for n in range(1, ENCODER_WINDOW + 1):
            w = torch.zeros(1, n * FRAME, 2, device=self.device)
            rvq_encode(self.enc.forward_features(w), self.quant, 8)
        d = self.device
        self.enc_in = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=d)
        self.enc_out = torch.zeros(8, dtype=torch.long, device=d)
        self.codes_use = torch.zeros(8, dtype=torch.long, device=d)
        self.dec_in = torch.zeros(1, 1, self.cfg.num_codebooks, dtype=torch.long, device=d)
        self.dec_out = torch.zeros(1, FRAME, 2, device=d)
        st = {}
        for _ in range(3):
            self.dec.decode_streaming(codes_to_embeddings(self.dec_in, self.dec_quant), st)
        self.dec_static = {k: v for k, v in st.items() if torch.is_tensor(v)}
        if not self.use_graph:
            return
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._body()
                self._enc_body()
                self._dec_body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()
        self.enc_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.enc_graph):
            self._enc_body()
        self.dec_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.dec_graph):
            self._dec_body()
        self.side = torch.cuda.Stream()
        self.ev_lm = torch.cuda.Event()
        self.dec_pinned = [torch.zeros(1, FRAME, 2).pin_memory() for _ in range(2)]
        self.reset()

    @torch.no_grad()
    def reset(self):
        for v in self.state.values():
            v.zero_()
        self.window = torch.zeros(0, 2, device=self.device)
        self.frames_in = 0
        self.frames_generated = 0
        self.dec_state = {}
        self.dec_calls = 0
        self.dec_pending = None
        self.enc_pending = None
        self.out_fifo = np.zeros((0, 2), np.float32)
        self.last_tokens = None

    def set_controls(self, **kw):
        self.controls.update({k: v for k, v in kw.items() if k in self.controls})
        self.dirty = True
        if kw.get("seed") is not None:
            torch.manual_seed(int(kw["seed"]))

    @torch.no_grad()
    def _refresh(self):
        c = self.controls
        role = c["role"]
        rows = [
            build_conditioning(self.cfg, c["style"], None, role,
                               c["cfg_musiccoca"], c["cfg_audio"], c["cfg_role"]),
            build_conditioning(self.cfg, c["live_style"], None, role if c["mirror_obeys_role"] else None,
                               c["cfg_musiccoca"], c["cfg_audio"], c["cfg_role"]),
        ]
        self.s_base.copy_(torch.tensor(rows, dtype=torch.long).reshape(2, 1, -1))
        self.s_temp.fill_(float(c["temperature"]))
        self.s_topk.fill_(int(c["top_k"]))
        self.s_alpha.fill_(float(c["dad_alpha"]))
        if c["logit_guidance"]:
            g = [float(c["coarse_style"]), float(c["fine_style"]), float(c["cutoff"])]
        else:
            g = [0.0, 0.0, 0.0]
        self.s_guidance.copy_(torch.tensor(g))
        self.dirty = False

    @torch.no_grad()
    def _lm_step(self, audio_tokens):
        c = self.controls
        if self.dirty:
            self._refresh()
        self.s_cond.copy_(self.s_base)
        if not torch.is_tensor(audio_tokens):
            audio_tokens = torch.tensor(audio_tokens, device=self.device)
        self.s_cond[:, 0, self.audio_slice] = audio_tokens[:self.audio_channels].to(torch.long) + self.audio_offset
        if c["force_silence"] or self.frames_generated < c["forced_silence_frames"]:
            self.s_forced.copy_(self.silence)
        else:
            self.s_forced.fill_(-1)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()
        self.frames_generated += 1
        return self.s_frame[:1]

    @torch.no_grad()
    def process(self, frame):
        x = torch.as_tensor(frame, dtype=torch.float32).to(self.device, non_blocking=True)
        self.window = torch.cat([self.window, x])[-ENCODER_WINDOW * FRAME:]
        self.frames_in += 1
        if self.frames_in >= 2:
            if self.enc_graph is not None and self.frames_in >= ENCODER_WINDOW and SERIAL:
                self.enc_in.copy_(self.window[None])
                self.enc_graph.replay()
                self.codes_use.copy_(self.enc_out)
                self.last_tokens = self.codes_use.clone()
                codes = self.codes_use
            elif self.enc_graph is not None and self.frames_in >= ENCODER_WINDOW:
                # The encoder for this frame runs on the side stream during the LM step; the LM consumes the
                # previous frame's tokens (one more frame of input latency).
                main = torch.cuda.current_stream()
                if self.enc_pending is None:
                    self.codes_use.copy_(self.last_tokens)
                else:
                    main.wait_event(self.enc_pending)
                    self.codes_use.copy_(self.enc_out)
                self.last_tokens = self.codes_use.clone()
                ev_win, ev_codes = torch.cuda.Event(), torch.cuda.Event()
                ev_win.record(main)
                ev_codes.record(main)
                with torch.cuda.stream(self.side):
                    self.side.wait_event(ev_win)
                    self.side.wait_event(ev_codes)
                    self.enc_in.copy_(self.window[None])
                    self.window.record_stream(self.side)
                    self.enc_graph.replay()
                    self.enc_pending = torch.cuda.Event()
                    self.enc_pending.record(self.side)
                codes = self.codes_use
            else:
                codes = rvq_encode(self.enc.forward_features(self.window[None]), self.quant, 8)[0, -2]
                self.last_tokens = codes
            frame_tokens = self._lm_step(codes)
            raw = (frame_tokens - self.cfg.num_reserved_tokens) % self.cfg.codebook_size
            if self.dec_graph is not None and self.dec_calls >= 2 and SERIAL:
                if self.dec_calls == 2:
                    for k, v in self.dec_static.items():
                        v.copy_(self.dec_state[k])
                self.dec_in.copy_(raw)
                self.dec_graph.replay()
                out = self.dec_out[0].float().cpu().numpy() * OUTPUT_GAIN
            elif self.dec_graph is not None and self.dec_calls >= 2:
                # Decode this frame on a side stream; its audio is returned on the next call (one frame later).
                if self.dec_calls == 2:
                    for k, v in self.dec_static.items():
                        v.copy_(self.dec_state[k])
                main = torch.cuda.current_stream()
                if self.dec_pending is not None:
                    main.wait_event(self.dec_pending[0])
                self.dec_in.copy_(raw)
                self.ev_lm.record(main)
                buf = self.dec_pinned[self.dec_calls % 2]
                with torch.cuda.stream(self.side):
                    self.side.wait_event(self.ev_lm)
                    self.dec_graph.replay()
                    buf.copy_(self.dec_out, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.side)
                prev, self.dec_pending = self.dec_pending, (ev, buf)
                out = None
                if prev is not None:
                    prev[0].synchronize()
                    out = prev[1][0].numpy() * OUTPUT_GAIN
            else:
                audio = self.dec.decode_streaming(codes_to_embeddings(raw, self.dec_quant), self.dec_state)
                out = (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
            self.dec_calls += 1
            if out is not None:
                self.out_fifo = np.concatenate([self.out_fifo, out])
        if self.out_fifo.shape[0] >= FRAME:
            y, self.out_fifo = self.out_fifo[:FRAME], self.out_fifo[FRAME:]
            return y
        return np.zeros((FRAME, 2), np.float32)
