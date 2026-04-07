# CLAUDE.md — Bible & Devotional YouTube Shorts Automation

## Project Overview

This is a fully local, automated pipeline that generates devotional YouTube Shorts from Bible RSS feeds. It uses a sequential RAM management strategy to run heavy AI models one at a time on a 16GB RAM machine.

---

## Hardware Context

- **CPU:** Ryzen 7 4800H (8 cores / 16 threads)
- **GPU:** GTX 1650 Ti — 4GB VRAM (too small for video generation models)
- **RAM:** 16GB — primary compute resource for all AI inference
- **OS:** Ubuntu 24
- **Python:** 3.11 via conda env named `comfyui`

### Critical RAM Rule
Never run two heavy models simultaneously. Each step must fully exit before the next starts. This is enforced by `pipeline.py` using `subprocess.run()` (blocking).

---

## Project Structure

```
/home/aibel/Documents/Code/Youtube/
├── pipeline.py              # Master orchestrator — runs all steps sequentially
├── step1_gemma.py           # RSS fetch + Gemma 4 script/prompt generation
├── step2_flux.py            # FLUX Schnell image generation
├── step3_musicgen.py        # MusicGen background music generation
├── step4_assemble.py        # FFmpeg Ken Burns + captions + audio assembly
├── jobs/
│   └── current_job.json     # Shared data file between all steps
├── flux/
│   └── flux_scene{1-5}.png  # Generated images output
├── audio/
│   └── track.wav            # Generated music output
├── output/
│   └── final_short.mp4      # Final assembled video
└── models/
    ├── flux/
    │   ├── flux1-schnell-Q4_K_S.gguf
    │   ├── t5-v1_1-xxl-encoder-Q4_K_M.gguf
    │   └── ae.safetensors
    └── ltxv/                # Reserved — not used (hardware limitation)
```

---

## Pipeline Steps

### Step 1 — step1_gemma.py
- Fetches verses from RSS feeds using `feedparser`
- Sends verses to Gemma 4 via `ollama` Python SDK
- Gemma selects best verse and generates: script, captions (5 lines), image prompts (5 prompts), music prompt
- Saves output to `jobs/current_job.json`
- Must fully exit before step 2 starts

### Step 2 — step2_flux.py
- Reads image prompts from `jobs/current_job.json`
- Generates 5 images using `stable_diffusion_cpp`
- Model: `flux1-schnell-Q4_K_S.gguf` + `t5-v1_1-xxl-encoder-Q4_K_M.gguf` + `ae.safetensors`
- Saves images to `flux/flux_scene{1-5}.png`
- Key settings: `sample_steps=8`, `cfg_scale=1.0`, `guidance=3.5`, `scheduler="discrete"`, `slg_scale=0.5`
- Must fully exit before step 3 starts

### Step 3 — step3_musicgen.py
- Reads music prompt from `jobs/current_job.json`
- Generates 30s audio using `audiocraft` MusicGen small
- Saves to `audio/track.wav`
- Requires `numpy<2` — do not upgrade numpy
- Must fully exit before step 4 starts

### Step 4 — step4_assemble.py
- Reads captions from `jobs/current_job.json`
- Applies Ken Burns (zoompan) effect to each image via FFmpeg
- Burns captions with fade in/out onto each clip
- Concatenates 5 clips (5s each = 25s total)
- Mixes music at 30% volume with 2s fade in/out
- Output: `output/final_short.mp4` at 576x1024, 25fps, H.264, AAC 192kbps

---

## Models

### Gemma 4 (LLM)
- **Name:** `gemma4:e4b-it-q8_0`
- **Interface:** Ollama — `ollama.generate(model="gemma4:e4b-it-q8_0", prompt=...)`
- **RAM:** ~11GB
- **Env:** Set `OLLAMA_KEEP_ALIVE=0` in `~/.zshrc` to force immediate unload

### FLUX Schnell (Image Generation)
- **Interface:** `stable_diffusion_cpp` — `StableDiffusion(diffusion_model_path=..., t5xxl_path=..., vae_path=...)`
- **Method:** `sd.generate_image(prompt=..., width=576, height=1024, sample_steps=8, cfg_scale=1.0)`
- **RAM:** ~10GB total (6.5GB model + 3.2GB T5 + 0.2GB VAE)
- **Note:** Uses CPU only — GPU has insufficient VRAM

### MusicGen Small (Music Generation)
- **Interface:** `audiocraft` — `MusicGen.get_pretrained("facebook/musicgen-small")`
- **RAM:** ~2GB
- **Note:** Requires `numpy<2` — audiocraft is incompatible with numpy 2.x

### Realistic Vision v5 (Alternative image model)
- **Location:** `/home/aibel/Documents/Code/ComfyUI/models/checkpoints/realisticVisionV60B1_v51HyperVAE.safetensors`
- **Interface:** `diffusers` — `StableDiffusionPipeline`
- **Key settings:** `clip_skip=2`, `guidance_scale=8.5`, `num_inference_steps=75`, `DPMSolverMultistepScheduler` with Karras sigmas
- **RAM:** ~2GB — much lighter than FLUX

---

## Key Decisions & Rationale

### Why Ken Burns instead of AI video generation
All local video generation models (LTX-Video, Wan 2.1, AnimateDiff) require either 8GB+ VRAM or exceed 16GB RAM. Ken Burns (FFmpeg zoompan filter) provides cinematic motion on still images with zero RAM cost and instant generation. This is the standard approach for successful devotional YouTube channels.

### Why FLUX Schnell over SD 1.5
FLUX Schnell produces significantly better prompt adherence and photorealism for biblical scenes. It fits in 16GB RAM with Q4 quantization. Apache 2.0 license — fully commercial.

### Why sequential steps instead of one script
16GB RAM cannot hold two models simultaneously. Running each step as a separate Python process guarantees full RAM release between steps via OS process cleanup.

### Why manual upload
Quality control before publishing. Auto-upload via YouTube Data API v3 is architecturally supported but intentionally not implemented.

### Why not SD 3.5 Medium
Requires 16GB+ RAM for the model alone, leaving no headroom for OS and inference buffers. Crashes consistently on this hardware.

---

## Environment Setup

```bash
# Activate conda env
conda activate comfyui

# Required env vars (already in ~/.zshrc)
export OLLAMA_KEEP_ALIVE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Run full pipeline
python pipeline.py

# Run individual steps
python step1_gemma.py
python step2_flux.py
python step3_musicgen.py
python step4_assemble.py
```

---

## Dependencies

```bash
pip install ollama feedparser
pip install stable-diffusion-cpp-python
pip install audiocraft
pip install "numpy<2"          # Critical — do not upgrade
pip install diffusers transformers accelerate
pip install imageio imageio-ffmpeg
pip install sentencepiece

# System
sudo apt install ffmpeg libavformat-dev libavcodec-dev libavdevice-dev \
  libavutil-dev libavfilter-dev libswscale-dev libswresample-dev pkg-config -y
```

---

## Common Issues & Fixes

| Issue | Fix |
|---|---|
| `OLLAMA_KEEP_ALIVE` not set | Add to `~/.zshrc`, not `~/.bashrc` (using zsh) |
| NumPy 2.x error in audiocraft | `pip install "numpy<2"` |
| CUDA OOM in any step | Add `torch.cuda.is_available = lambda: False` to force CPU |
| Gemma returns invalid JSON | Add JSON extraction with markdown fence stripping |
| FFmpeg zoompan jitter | Use `z='min(zoom+0.0008,1.3)'` — small increment prevents shake |
| FLUX black image | Caused by float16 + GPU combo — use float32 on CPU only |
| SD 3.5 Medium killed by OS | Model too large for 16GB RAM — do not use |
| `txt_to_img` not found | stable_diffusion_cpp uses `generate_image` not `txt_to_img` |

---

## Output Spec

| Property | Value |
|---|---|
| Resolution | 576 × 1024 (9:16 vertical) |
| Frame rate | 25fps |
| Duration | ~25 seconds |
| Video codec | H.264, CRF 18, preset slow |
| Audio codec | AAC 192kbps stereo |
| Music volume | 30% with 2s fade in/out |
| Caption style | White text, black border, center bottom, fade in/out |
| Format | MP4 |

---

## RSS Feed Sources

- Bible Gateway verse of the day — `https://www.biblegateway.com/votd/get/?format=atom&version=NIV`
- Our Daily Bread devotional — `https://odb.org/feed/`
- Desiring God blog — `https://www.desiringgod.org/blog.rss`

---

## What NOT to do

- Do not run `pip install --upgrade numpy` — breaks audiocraft
- Do not run two pipeline steps simultaneously — will OOM
- Do not try to run LTX-Video, Wan 2.1 14B, or SD 3.5 Large — all exceed hardware limits
- Do not use `enable_model_cpu_offload()` with float16 — causes black image output
- Do not edit `~/.bashrc` — shell is zsh, use `~/.zshrc`
- Do not use `from_single_file` with newer diffusers versions for local paths — use HF repo ID instead
