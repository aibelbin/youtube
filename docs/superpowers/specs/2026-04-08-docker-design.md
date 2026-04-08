# Docker Design — Bible Devotional YouTube Shorts Pipeline

**Date:** 2026-04-08
**Status:** Approved

---

## Goal

Package the pipeline into a Docker image that runs continuously on a dedicated PC,
generating batches of 5 videos indefinitely without human intervention.

---

## Target Hardware

- **CPU:** Intel i5 (exact model unknown), no GPU
- **RAM:** 16GB
- **OS:** Ubuntu Server 24.04 LTS (fresh install recommended)
- **Use:** 100% dedicated to this pipeline — no other workloads

---

## Architecture

### Base Image

`ubuntu:24.04` — matches current dev environment, well-supported, minimal desktop overhead.

### Python Environment

Python 3.11 installed via system packages (not conda — conda adds unnecessary overhead in containers).
All pip dependencies installed at image build time.

### Ollama

Ollama daemon runs inside the container as a background process started by `run_loop.sh`.
Gemma model is pulled at first run into the host-mounted models volume.

### CPU-Only Enforcement

`CUDA_VISIBLE_DEVICES=""` and `PYTORCH_CUDA_ALLOC_CONF` set in environment.
No CUDA packages installed in the image — keeps image lean and avoids wasted GPU probe time.

---

## Files Added to Repo

| File | Purpose |
|------|---------|
| `Dockerfile` | Build the pipeline image |
| `docker-compose.yml` | Run config: volumes, env vars, restart policy, shm |
| `run_loop.sh` | Entrypoint: model download + infinite generation loop |
| `setup_host.sh` | One-time host setup: install Docker, create dirs, launch compose |
| `.dockerignore` | Exclude models/, output/, flux/, audio/, jobs/ from build context |

---

## Model Download Strategy (First Run)

All models download into the host-mounted `/home/ubuntu/youtube-models` volume on first run.
Subsequent container restarts and image upgrades skip download if files already exist.

| Model | Source | Size |
|-------|--------|------|
| `gemma4:e4b-it-q8_0` | Ollama pull | ~11GB |
| `flux1-schnell-Q4_K_S.gguf` | HuggingFace CLI | ~6.5GB |
| `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | HuggingFace CLI | ~3.2GB |
| `ae.safetensors` | HuggingFace CLI | ~0.2GB |
| `facebook/musicgen-small` | audiocraft auto-download on first use | ~2GB |

**Estimated first-run download time:** 45–90 minutes (network dependent).
**Estimated per-video generation time on i5:** 2–4 hours (FLUX is the bottleneck).

---

## run_loop.sh Behavior

```
1. Start Ollama daemon in background (ollama serve &)
2. Poll until Ollama API is ready
3. Pull gemma4:e4b-it-q8_0 if not already present
4. Download FLUX models via huggingface-cli if not present in /app/models
5. LOOP FOREVER:
   a. python pipeline.py --count 5
   b. On success:
      - Rename output files with ISO timestamp:
        final_short_1.mp4 → final_short_2026-04-08T14-30_1.mp4
      - Sleep 5s
      - Repeat
   c. On failure:
      - Log error with timestamp
      - Sleep 30s (backoff)
      - Repeat (pipeline.py supports --from N to resume, but loop restarts from step 1)
```

Videos accumulate indefinitely in `/home/ubuntu/youtube-output`. No overwrites.

---

## Docker Compose Config

```yaml
services:
  pipeline:
    build: .
    restart: always           # auto-recover from any crash
    shm_size: 8gb             # generous — dedicated machine, prevents PyTorch OOM
    volumes:
      - /home/ubuntu/youtube-output:/app/output
      - /home/ubuntu/youtube-models:/app/models
    environment:
      - OLLAMA_KEEP_ALIVE=0
      - CUDA_VISIBLE_DEVICES=
      - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## setup_host.sh (run once on dedicated PC)

1. Install Docker Engine + Docker Compose plugin
2. Add current user to `docker` group
3. Create `/home/ubuntu/youtube-output` and `/home/ubuntu/youtube-models`
4. Clone the repo
5. `docker compose up -d --build`

---

## Output Naming

Each batch of 5 videos gets timestamped at rename time:

```
final_short_2026-04-08T06-00_1.mp4
final_short_2026-04-08T06-00_2.mp4
...
final_short_2026-04-08T06-00_5.mp4
final_short_2026-04-10T14-30_1.mp4   ← next batch
...
```

Plug in USB, copy desired files, leave the rest. Container keeps running.

---

## What Is NOT in the Image

- No desktop environment
- No CUDA / GPU drivers
- No conda (replaced by system Python + pip)
- No model files baked in (all downloaded at runtime into mounted volume)

---

## Constraints & Non-Goals

- Auto-upload to YouTube is intentionally not implemented (quality review before publishing)
- Samba share not in scope for v1 — can be added as a second compose service later
- No web UI — SSH only for management
