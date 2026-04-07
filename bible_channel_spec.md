# Bible & Devotional YouTube Shorts Automation — Design Specification

**Date:** 2026-04-05  
**Status:** Draft  
**Language/Tech Stack:** Python 3.11, FFmpeg, Ollama, Shell

---

## 1. Overview

### 1.1 Description

An automated pipeline that fetches daily Bible verses from RSS feeds, uses a local LLM to generate devotional scripts and image prompts, generates biblical scene images using FLUX, applies cinematic Ken Burns motion effects, generates background music, and assembles everything into a YouTube Shorts-ready MP4 video.

### 1.2 Goals

- Generate 4–5 devotional YouTube Shorts per day with minimal manual effort
- Run entirely locally with no paid APIs or subscriptions
- Manage RAM carefully by running each heavy model sequentially and unloading between steps
- Produce broadcast-quality 9:16 vertical video at 576x1024 resolution
- Manual upload retained for quality control

### 1.3 Non-Goals

- Auto-uploading to YouTube
- Real-time or live video generation
- Talking head / avatar / lip-sync video
- True AI video generation (requires hardware beyond current spec)
- Running multiple pipeline stages simultaneously

---

## 2. Architecture

### 2.1 High-Level Architecture

```
RSS Feeds
    │
    ▼
[Step 1] Gemma 4 (Ollama)
    │  - Selects best verse
    │  - Generates script, captions, image prompts, music prompt
    │  - Saves to jobs/current_job.json
    │  - Fully unloads from RAM
    ▼
[Step 2] FLUX Schnell (stable-diffusion-cpp-python)
    │  - Reads image prompts from JSON
    │  - Generates 5 biblical scene images
    │  - Saves to flux/flux_scene{1-5}.png
    │  - Fully unloads from RAM
    ▼
[Step 3] MusicGen Small (audiocraft)
    │  - Reads music prompt from JSON
    │  - Generates 30s orchestral background track
    │  - Saves to audio/track.wav
    │  - Fully unloads from RAM
    ▼
[Step 4] FFmpeg Assembly
    │  - Applies Ken Burns effect to each image (5s per clip)
    │  - Burns captions onto each clip
    │  - Concatenates all 5 clips
    │  - Mixes background music at 30% volume with fade in/out
    │  - Outputs final 576x1024 MP4
    ▼
output/final_short.mp4
    │
    ▼
Manual review & YouTube upload
```

### 2.2 Components

- **step1_gemma.py** — RSS fetch + LLM script/prompt generation
- **step2_flux.py** — Image generation from prompts
- **step3_musicgen.py** — Background music generation
- **step4_assemble.py** — FFmpeg Ken Burns + caption + audio assembly
- **pipeline.py** — Master orchestrator that runs all steps sequentially
- **jobs/current_job.json** — Shared data file passed between steps

---

## 3. Configuration / Context

### 3.1 Environment / Tenancy Model

Single tenant — runs locally on one machine. No cloud services. No accounts required.

### 3.2 Resource Organization

```
Youtube/
├── jobs/               # JSON job files shared between pipeline steps
├── flux/               # Generated images (flux_scene1-5.png)
├── audio/              # Generated music (track.wav)
├── output/             # Final assembled videos
├── models/
│   ├── flux/           # FLUX Schnell GGUF + VAE + T5 encoder
│   ├── ltxv/           # LTX-Video (unused - hardware limitation)
│   └── animatediff/    # AnimateDiff (unused - hardware limitation)
├── step1_gemma.py
├── step2_flux.py
├── step3_musicgen.py
├── step4_assemble.py
└── pipeline.py
```

### 3.3 Data Models

```json
{
  "selected_verse": "For God so loved the world that he gave his only Son",
  "reference": "John 3:16",
  "script": "30 second devotional reflection in 5 sentences",
  "captions": [
    "For God so loved the world",
    "that he gave his only Son",
    "— John 3:16",
    "His love knows no bounds",
    "Trust in Him today"
  ],
  "image_prompts": [
    "RAW photo, ancient Jerusalem at golden hour, dome of the rock...",
    "RAW photo, ancient Bible open on wooden table, soft morning light...",
    "RAW photo, sea of galilee at golden hour, calm water...",
    "RAW photo, ancient olive trees in gethsemane, golden light...",
    "RAW photo, wooden cross on hill at sunset, dramatic golden sky..."
  ],
  "music_prompt": "calm orchestral music, peaceful devotional, soft strings, cinematic"
}
```

---

## 4. API / Interfaces

### 4.1 Ollama — Gemma 4

**Model:** `gemma4:e4b-it-q8_0`  
**Interface:** Local HTTP via `ollama` Python SDK  
**Input:** RSS verse list as plain text prompt  
**Output:** JSON string parsed into `current_job.json`

### 4.2 FLUX Schnell — stable-diffusion-cpp

**Model:** `flux1-schnell-Q4_K_S.gguf` + `t5-v1_1-xxl-encoder-Q4_K_M.gguf` + `ae.safetensors`  
**Interface:** `stable_diffusion_cpp` Python library  
**Input:** image prompt string from `current_job.json`  
**Output:** PIL Image saved as PNG

### 4.3 MusicGen Small — audiocraft

**Model:** `facebook/musicgen-small`  
**Interface:** `audiocraft` Python library  
**Input:** music prompt string from `current_job.json`  
**Output:** WAV audio file

### 4.4 FFmpeg — Assembly

**Interface:** Python `subprocess`  
**Input:** 5 PNG images + 1 WAV file + 5 caption strings  
**Output:** Final MP4 at 576x1024, 25fps, H.264, AAC audio

---

## 5. Core Design

### 5.1 Sequential RAM Management

Each step runs as a completely separate Python process. When a step finishes, Python exits and fully releases RAM before the next step starts. This is critical given the 16GB RAM constraint.

```
RAM budget:
- OS + background:     ~2-3GB
- Gemma 4 (q8):        ~11GB   → unloads after step 1
- FLUX Q4 + T5 Q4:     ~10GB   → unloads after step 2
- MusicGen small:       ~2GB   → unloads after step 3
- FFmpeg:               ~0.5GB → negligible
```

### 5.2 Extensibility

- New RSS sources: add URLs to the feed list in step1_gemma.py
- New image styles: modify prompt templates in step1_gemma.py
- Better video model: replace Ken Burns in step4_assemble.py when hardware improves
- Auto-upload: add YouTube Data API v3 call after step 4

---

## 6. Data Processing / Transformation

### 6.1 Input Format

- RSS feeds returning XML/Atom with `title` and `summary` fields
- Gemma receives plain text, returns JSON

### 6.2 Transformation Logic

1. RSS → feedparser → list of verse dicts
2. Verse list → Gemma prompt → JSON job file
3. JSON image prompts → FLUX → 576x1024 PNG images
4. JSON music prompt → MusicGen → 30s WAV
5. Images + captions → FFmpeg zoompan → 5s clips per image
6. Clips + WAV → FFmpeg concat + amix → final MP4

### 6.3 Output Format

```
output/final_short.mp4
- Resolution:  576 x 1024 (9:16 vertical)
- Frame rate:  25fps
- Duration:    ~25 seconds (5 clips × 5s)
- Video codec: H.264, CRF 18
- Audio codec: AAC 192kbps
- Music vol:   30% with 2s fade in/out
```

---

## 7. Data Flow

### 7.1 Main Flow

```
1. pipeline.py starts
2. Runs step1_gemma.py → jobs/current_job.json written
3. Waits for step1 process to fully exit
4. Runs step2_flux.py → flux/flux_scene{1-5}.png written
5. Waits for step2 process to fully exit
6. Runs step3_musicgen.py → audio/track.wav written
7. Waits for step3 process to fully exit
8. Runs step4_assemble.py → output/final_short.mp4 written
9. Pipeline complete — user reviews and uploads manually
```

### 7.2 Alternate Flow

```
1. User can run any step independently for testing
2. User can re-run step2 only to regenerate images with same prompts
3. User can re-run step4 only to change captions or music without regenerating images
```

---

## 8. Failure Handling

| Scenario | Behavior |
|---|---|
| RSS feed unavailable | Skip that feed, use others. Fail if all feeds down |
| Gemma returns invalid JSON | Retry once with stricter prompt. Log and exit if fails again |
| FLUX runs out of RAM | Reduce num_frames or resolution in step2_flux.py |
| MusicGen fails | Fall back to a pre-downloaded royalty free WAV from Pixabay |
| FFmpeg error | Log full FFmpeg stderr output for debugging |
| Image file missing | Step 4 checks all 5 images exist before starting assembly |

---

## 9. Project Structure

```
Youtube/
├── pipeline.py              # Master orchestrator
├── step1_gemma.py           # RSS + LLM script generation
├── step2_flux.py            # Image generation
├── step3_musicgen.py        # Music generation
├── step4_assemble.py        # FFmpeg video assembly
├── jobs/
│   └── current_job.json     # Shared job data between steps
├── flux/
│   └── flux_scene{1-5}.png  # Generated images
├── audio/
│   └── track.wav            # Generated music
├── output/
│   └── final_short.mp4      # Final video
└── models/
    ├── flux/                # FLUX model files
    └── ltxv/                # LTX-Video (reserved)
```

---

## 10. Configuration

### 10.1 Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| OLLAMA_KEEP_ALIVE | Yes | 0 | Force Gemma to unload immediately after use |
| PYTORCH_CUDA_ALLOC_CONF | No | expandable_segments:True | Reduce GPU memory fragmentation |

### 10.2 RSS Feed Sources

| Feed | URL | Content Type |
|---|---|---|
| Our Daily Bread | `https://feeds.feedburner.com/ourdailybread` | Daily devotionals |
| Desiring God | `https://www.desiringgod.org/articles.xml` | Theological articles |
| Got Questions | `https://www.gotquestions.org/rss.xml` | Biblical Q&A |

### 10.3 Model Configuration

| Model | Location | RAM Usage |
|---|---|---|
| Gemma 4 q8 | Ollama managed | ~11GB |
| FLUX Schnell Q4_K_S | models/flux/ | ~6.5GB |
| T5 encoder Q4_K_M | models/flux/ | ~3.2GB |
| FLUX VAE | models/flux/ | ~0.2GB |
| MusicGen small | HF cache | ~2GB |

---

## 11. Observability

### 11.1 Logging

- Each step prints progress to stdout with step number and status
- FFmpeg stderr captured and printed on error
- Job JSON saved permanently for debugging

### 11.2 Health Checks

- Step 4 verifies all 5 images exist before assembly
- Step 4 verifies audio file exists before assembly
- JSON parsed and validated after Gemma output

---

## 12. Dependencies

| Library | Version | Purpose |
|---|---|---|
| ollama | latest | Gemma 4 interface |
| stable-diffusion-cpp-python | latest | FLUX image generation |
| audiocraft | latest | MusicGen music generation |
| feedparser | latest | RSS feed parsing |
| ffmpeg (system) | 6.x+ | Video assembly |
| torch | 2.6.0 | ML backend |
| diffusers | 0.37.1 | Model loading utilities |
| Pillow | latest | Image handling |
| numpy | <2.0 | Numerical backend (audiocraft constraint) |

---

## 13. Security

- Authentication: None — fully local, no external APIs
- Authorization: N/A
- Secrets: No secrets required. HF token used only once for gated model download, not stored in code
- Content: All generated content reviewed manually before upload

---

## 14. Deployment

- Runtime: Local Ubuntu 24 machine — no cloud deployment
- Hardware: Ryzen 7 4800H, GTX 1650 Ti 4GB VRAM, 16GB RAM
- Execution: Manual trigger via `python pipeline.py`
- Scheduling: Manual — user runs pipeline when ready
- Upload: Manual via YouTube Studio after quality review
