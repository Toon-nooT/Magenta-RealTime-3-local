
# Magenta RT 3: local real-time accompaniment

A local, single-GPU version of the Magenta RealTime 3 (`mrt3_base`) accompaniment demo. You play or sing into the browser, and the model generates accompaniment live, one 40 ms frame of 48 kHz stereo audio at a time.

This is a port of the Hugging Face Space [magenta-community/magenta-rt3](https://huggingface.co/spaces/magenta-community/magenta-rt3).

Note: the official [Magenta RealTime 3 site](https://magenta.withgoogle.com/mrt3) only offers the HelloA2A app for macOS (Apple Silicon) and lists an M2 Max / M3 Pro or higher as the requirement. This repo was made with the intent to have it also running on a Windows and NVIDIA CUDA setup.

![Magenta RT 3 browser interface](docs/screenshot.png)

## Goal

Run MRT3 live on a consumer NVIDIA laptop GPU at 25 frames per second or better (one 40 ms frame every 40 ms), with the same kind of browser demo as the Space, and without the Space's session limit. It needs an NVIDIA GPU with CUDA. It was only tested on Windows.

## What was done and why

1. **Measure first.** The starting point on an RTX PRO 1000 (Blackwell, 8 GB) was about 78 ms p50 per frame, or 12.8 fps. Per-stage timing showed the LM body took about 52 ms. Most of that was many small GPU kernels, not memory bandwidth, so the work targeted kernel count and overlap.
2. **Speed up the engine** (`mrt3_torch/`):
   - CUDA graphs for the steady-state encoder, LM and decoder, and a cached STFT window.
   - In-place ring-buffer KV caches for the LM, with fused norms, RoPE and QKV projections.
   - Codec work runs on a side CUDA stream, overlapping with the LM.
   - Decoder weights in bf16 by default (`MRT3_CODEC_DTYPE=fp32` opts out), with contiguous OIHW convolution weights.
   - FP8 LM weights by default (`MRT3_FP8`). With a persistent padded activation buffer, the LM graph dropped from 38.0 ms to 25.75 ms.
3. **Rejected.** A NVFP4 pilot was slower and less accurate. bf16 for the encoder gave no speedup and changed about 4% of the encoder codes, so the encoder stays fp32.
4. **Serve it locally** (`app.py`). One engine runs on one GPU in one dedicated thread, because all CUDA work must stay on that thread. Browsers talk to it over a websocket (`/ws`) for audio, and a Gradio API (`run_session`) starts sessions. Only one session runs at a time.
5. **Make it observable.** GPU time per frame is measured with CUDA events, because host timers around asynchronous CUDA work were misleading. The UI shows engine state, GPU ms per frame, server round-trip time and an input level meter.
6. **Remove the session limit for local use.** The Space's default session length is 60 seconds. Locally the limit is off by default. Set `MRT3_SESSION_SECONDS` to a number to add one back.
7. **UI tweaks.** Several small changes to the browser UI for live use.

Smoke benchmark result (`scripts/smoke.py`, pipelined): p50 31.4 ms and p95 33.9 ms per frame, about 31.7 fps. That is above the 25 fps goal on this machine. Serial mode (`MRT3_SERIAL`): p50 32.1 ms and p95 35.3 ms.

## Requirements

- Windows with PowerShell. The helper script is PowerShell; the Python code is not tested elsewhere.
- Python 3.12.
- An NVIDIA GPU with CUDA. Tested on an RTX PRO 1000 Blackwell laptop GPU (8 GB, sm_120) with PyTorch 2.11.0+cu128. The cu128 wheels need a recent NVIDIA driver.
- The default FP8 LM weights need an Ada or newer GPU (sm_89 or later; not tested on older cards). On older GPUs set `MRT3_FP8=0`.
- [Git LFS](https://git-lfs.com) to download the demo clips and some presets. Run `git lfs install` once before cloning. Without it, those files are text pointers, not audio.
- [ffmpeg](https://ffmpeg.org) on PATH, used by `scripts/smoke.py`.
- About 10 GB of disk space for the model checkpoints.
- Internet access in the browser. The UI loads `@gradio/client` from jsdelivr and fonts from Google Fonts.

## Quick start

Run these from the repo root.

```powershell
# Once per Windows user, so the helper script can run:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

py -3.12 -m venv .venv
. .\scripts\env.ps1                 # sets HF_HOME to .hf\ and activates .venv
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860.

The first start downloads the checkpoints from `google/magenta-realtime-3` into `.hf\`, then loads the model. Loading takes several minutes and is CPU-bound. The page shows the engine state; the server prints `[engine] ready` when it can accept sessions.

Check the server with `GET /health`, which returns the engine state.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `MRT3_HOST` | `127.0.0.1` | Address the server listens on. |
| `MRT3_PORT` | `7860` | Port the server listens on. |
| `MRT3_SESSION_SECONDS` | unset (no limit) | Set to a number of seconds to cap each session. |
| `MRT3_FP8` | `temporal,depth,encoder` | FP8 weights for these LM parts. `0` keeps bf16. |
| `MRT3_CODEC_DTYPE` | `bf16` | Decoder weight dtype. `fp32` opts out. |
| `MRT3_SERIAL` | unset | Run codec graphs in line, with no extra input/output latency. |

## Repository layout

- `app.py`: Gradio and FastAPI server, engine thread, sessions, websocket audio.
- `mrt3_torch/`: PyTorch engine (`engine.py`), model (`mrt3.py`), FP8 weights (`quant.py`), and the SpectroStream codec (`spectrostream*.py`).
- `magenta_rt/`: upstream support code (audio helpers, config, paths, MusicCoCa style embedding).
- `static/`: browser UI (`index.html`), demo clips, and presets.
- `scripts/`: benchmarks, parity checks and profilers. See below.
- `requirements.txt`: Python dependencies. PyTorch is installed separately (see Quick start).

## Scripts

Run from the repo root after `. .\scripts\env.ps1`, for example `python scripts\smoke.py`.

- `smoke.py`: offline run over a demo clip. Writes `out.wav` and reports frame times. The output needs a listening check.
- `graph_timing.py`, `section_timing.py`, `kernel_profile.py`: timing of the CUDA graphs, per-section p50/p95, and kernel counts.
- `lm_parity.py`, `lm_multistep.py`: compare LM outputs with a reference.
- `fp8_bench.py`, `decoder_precision.py`: bf16 against fp8 and fp32 timing and error.
- `nvfp4_pilot.py`: the rejected NVFP4 experiment, kept for reference. Needs `torchao`, which is not in `requirements.txt`.

## Limitations

- One GPU, one session at a time (`MAX_SESSIONS = 1`).
- Tested on one laptop GPU only.
- The browser decodes M4A clips and needs microphone permission for live input.
- The server is for local use. It has no authentication and listens on `127.0.0.1` by default.

## License and credits

Code is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)). Files in `magenta_rt/` and `mrt3_torch/` carry Google LLC copyright headers. Model weights are not included in this repository. They are downloaded from [google/magenta-realtime-3](https://huggingface.co/google/magenta-realtime-3) and are licensed under CC-BY-4.0 (see the model card).
