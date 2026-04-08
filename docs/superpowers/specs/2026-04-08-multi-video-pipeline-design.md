# Multi-Video Pipeline Design

**Date:** 2026-04-08  
**Status:** Approved

## Overview

Extend the existing single-video pipeline to generate N different devotional YouTube Shorts in one run, loading each AI model only once and processing all N jobs before unloading. N is configurable via `--count` CLI argument.

---

## Pipeline Flow

```
Step 1: fetch RSS once → Gemma × N calls → jobs/job_1.json … job_N.json  (Gemma unloads)
Step 2: load FLUX once → 5 images × N jobs → flux/job_N/scene_{1-5}.png  (FLUX unloads)
Step 3: load MusicGen once → 1 track × N jobs → audio/track_N.wav         (MusicGen unloads)
Step 4: FFmpeg × N jobs → output/final_short_N.mp4
```

---

## CLI Changes

### `pipeline.py`

- Add `--count N` argument (default: 1, preserves existing single-video behavior)
- Forward count to each step via command-line args: `[sys.executable, script, "--count", str(count)]`
- `--from` resume logic: if `--count` is omitted when resuming, infer count by globbing existing `jobs/job_*.json` files

---

## File Naming & Layout

All outputs are namespaced by job index (1-based).

```
jobs/
  job_1.json … job_N.json

flux/
  job_1/
    scene_1.png … scene_5.png
  job_2/
    scene_1.png … scene_5.png
  …

audio/
  track_1.wav … track_N.wav

output/
  job_1/
    clip_1.mp4 … clip_5.mp4
    concat.txt
    joined.mp4
  job_2/
    …
  final_short_1.mp4 … final_short_N.mp4
```

Old single-file paths (`current_job.json`, `flux_scene*.png`, `track.wav`, `final_short.mp4`) are removed entirely.

Each step deletes its own stale outputs at the start of a fresh run (not on `--from` resume):
- Step 1 deletes `jobs/job_*.json`
- Step 2 deletes `flux/job_*/`
- Step 3 deletes `audio/track_*.wav`
- Step 4 deletes `output/job_*/` and `output/final_short_*.mp4`

---

## Step 1 — `step1_gemma.py`

- Accept `--count N` argument
- Fetch RSS feeds once
- Loop N times calling Gemma:
  - Each call appends a "do not select these already-used references" instruction built from previously picked `reference` values
  - Each call reuses the existing prompt, JSON extraction, and validation logic unchanged
- Save `jobs/job_1.json` … `jobs/job_N.json`

---

## Step 2 — `step2_flux.py`

- Accept `--count N` argument
- Load FLUX model once before the loop
- For each job i in 1…N:
  - Read `jobs/job_i.json`
  - Generate 5 images using existing settings (unchanged)
  - Save to `flux/job_i/scene_{1-5}.png`
- Process exits, FLUX RAM is released

---

## Step 3 — `step3_musicgen.py`

- Accept `--count N` argument
- Load MusicGen once before the loop
- For each job i in 1…N:
  - Read `jobs/job_i.json`
  - Generate 30s track using existing settings (unchanged)
  - Save to `audio/track_i.wav`
- Process exits, MusicGen RAM is released

---

## Step 4 — `step4_assemble.py`

- Accept `--count N` argument
- For each job i in 1…N:
  - Read `jobs/job_i.json`
  - Verify images at `flux/job_i/scene_{1-5}.png`
  - Verify audio at `audio/track_i.wav`
  - Generate 5 clips with Ken Burns + captions → `output/job_i/clip_{1-5}.mp4`
  - Concatenate → `output/job_i/joined.mp4`
  - Mix audio → `output/final_short_i.mp4`
  - Clean up intermediate files in `output/job_i/`

---

## What Does Not Change

- Ken Burns effects, caption rendering, FFmpeg settings — unchanged
- FLUX generation settings (steps, cfg_scale, guidance, etc.) — unchanged
- MusicGen generation params — unchanged
- Gemma model, prompt structure, JSON validation — unchanged
- RAM strategy: one model loaded at a time, sequential subprocess isolation

---

## Error Handling

- If any Gemma call fails after retry, the whole step 1 exits with error (consistent with current behavior)
- If any image/audio/video fails, the step exits immediately pointing to `--from N` resume
- Resume with `--from 2 --count N` to skip step 1 and reuse existing job files
