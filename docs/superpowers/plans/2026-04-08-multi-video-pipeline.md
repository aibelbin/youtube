# Multi-Video Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the pipeline to generate N different devotional YouTube Shorts per run, loading each AI model once and processing all N jobs before unloading.

**Architecture:** `pipeline.py` accepts `--count N` and forwards it to each step script via CLI args. Step 1 calls Gemma N times (tracking used verses to avoid duplicates) and saves N job files. Steps 2-4 load their model once, then loop over all N jobs. All outputs are namespaced by 1-based job index.

**Tech Stack:** Python 3.11, argparse, glob, shutil, ollama, stable_diffusion_cpp, audiocraft, FFmpeg

---

## File Map

| File | Change |
|---|---|
| `pipeline.py` | Add `--count`, forward to steps, infer count on resume |
| `step1_gemma.py` | Add `--count`, loop N Gemma calls with exclusion tracking, clean stale jobs |
| `step2_flux.py` | Add `--count`, load FLUX once, loop N jobs with per-job image dirs |
| `step3_musicgen.py` | Add `--count`, load MusicGen once, loop N jobs |
| `step4_assemble.py` | Add `--count`, extract `assemble_video(i)` helper, loop N jobs |
| `tests/test_pipeline.py` | New — tests count inference logic |
| `tests/test_step1.py` | New — tests prompt exclusion and job file naming |
| `tests/test_step4.py` | New — tests file path logic for clips/audio/output |

---

## Task 1: Update `pipeline.py` — `--count` arg and count inference

**Files:**
- Modify: `pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_pipeline.py`:

```python
import glob
import json
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_infer_count_from_job_files():
    """infer_count_from_jobs returns number of job_N.json files found."""
    from pipeline import infer_count_from_jobs

    with tempfile.TemporaryDirectory() as tmpdir:
        jobs_dir = os.path.join(tmpdir, "jobs")
        os.makedirs(jobs_dir)
        for i in range(1, 4):
            open(os.path.join(jobs_dir, f"job_{i}.json"), "w").close()

        assert infer_count_from_jobs(tmpdir) == 3


def test_infer_count_returns_1_when_no_jobs():
    """infer_count_from_jobs returns 1 when no job files exist."""
    from pipeline import infer_count_from_jobs

    with tempfile.TemporaryDirectory() as tmpdir:
        assert infer_count_from_jobs(tmpdir) == 1
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_pipeline.py -v
```

Expected: `ImportError` or `ModuleNotFoundError` — `infer_count_from_jobs` doesn't exist yet.

- [ ] **Step 3: Implement changes in `pipeline.py`**

Replace the entire file:

```python
"""Master orchestrator — runs all 4 pipeline steps sequentially.

Each step runs as a separate Python process to ensure full RAM release
between steps. This is critical on 16GB RAM where each model uses 2-11GB.

Usage:
    python pipeline.py                     # Run all steps, 1 video
    python pipeline.py --count 4           # Run all steps, 4 videos
    python pipeline.py --from 2            # Resume from step 2 (count inferred from job files)
    python pipeline.py --from 2 --count 4  # Resume from step 2, 4 videos
"""

import argparse
import glob
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    (1, "RSS + Gemma 4 script generation", "step1_gemma.py"),
    (2, "FLUX Schnell image generation", "step2_flux.py"),
    (3, "MusicGen music generation", "step3_musicgen.py"),
    (4, "FFmpeg video assembly", "step4_assemble.py"),
]


def infer_count_from_jobs(base_dir):
    """Return number of existing job_N.json files, or 1 if none found."""
    pattern = os.path.join(base_dir, "jobs", "job_*.json")
    found = glob.glob(pattern)
    return len(found) if found else 1


def main():
    parser = argparse.ArgumentParser(description="Bible Devotional Shorts Pipeline")
    parser.add_argument(
        "--from", type=int, default=1, dest="from_step",
        help="Start from this step number (1-4). Use to resume after a failure.",
    )
    parser.add_argument(
        "--count", type=int, default=None,
        help="Number of videos to generate (default: 1, or inferred from job files when resuming).",
    )
    args = parser.parse_args()

    # Infer count from existing job files when resuming without explicit --count
    if args.count is None:
        if args.from_step > 1:
            args.count = infer_count_from_jobs(BASE_DIR)
            print(f"Inferred --count {args.count} from existing job files.")
        else:
            args.count = 1

    print("=" * 50)
    print(f"Bible Devotional Shorts — Pipeline ({args.count} video(s))")
    print("=" * 50)

    for step_num, description, script in STEPS:
        if step_num < args.from_step:
            print(f"\nSkipping step {step_num}: {description}")
            continue

        print(f"\n{'=' * 50}")
        print(f"Step {step_num}: {description}")
        print(f"{'=' * 50}\n")

        script_path = os.path.join(BASE_DIR, script)
        result = subprocess.run(
            [sys.executable, script_path, "--count", str(args.count)],
            cwd=BASE_DIR,
        )

        if result.returncode != 0:
            print(f"\nERROR: Step {step_num} ({description}) failed with exit code {result.returncode}")
            print(f"Fix the issue and resume with: python pipeline.py --from {step_num} --count {args.count}")
            sys.exit(1)

        print(f"\n--- Step {step_num} complete ---")

    final_dir = os.path.join(BASE_DIR, "output")
    print(f"\n{'=' * 50}")
    print("Pipeline complete!")
    for i in range(1, args.count + 1):
        print(f"  Video {i}: {os.path.join(final_dir, f'final_short_{i}.mp4')}")
    print("Review videos and upload to YouTube Studio.")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_pipeline.py -v
```

Expected:
```
PASSED tests/test_pipeline.py::test_infer_count_from_job_files
PASSED tests/test_pipeline.py::test_infer_count_returns_1_when_no_jobs
```

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_pipeline.py
git commit -m "feat: add --count arg and count inference to pipeline.py"
```

---

## Task 2: Update `step1_gemma.py` — N Gemma calls with verse exclusion

**Files:**
- Modify: `step1_gemma.py`
- Create: `tests/test_step1.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_step1.py`:

```python
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_build_prompt_no_exclusions():
    """build_prompt with empty used_references has no exclusion line."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=[])
    assert "Do NOT select" not in prompt


def test_build_prompt_with_exclusions():
    """build_prompt includes exclusion instruction when references are provided."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=["John 3:16", "Psalm 23:1"])
    assert "Do NOT select" in prompt
    assert "John 3:16" in prompt
    assert "Psalm 23:1" in prompt


def test_build_prompt_exclusions_at_end():
    """Exclusion instruction appears after the JSON template."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=["Romans 8:28"])
    assert prompt.index("Do NOT select") > prompt.index("music_prompt")
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_step1.py -v
```

Expected: `TypeError` — `build_prompt` doesn't accept `used_references` yet.

- [ ] **Step 3: Implement changes in `step1_gemma.py`**

Replace the entire file:

```python
"""Step 1: Fetch Bible verses from RSS feeds and generate devotional content via Gemma 4."""

import argparse
import feedparser
import glob
import json
import ollama
import os
import re
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")

RSS_FEEDS = [
    "https://www.biblegateway.com/votd/get/?format=atom&version=NIV",
    "https://odb.org/feed/",
    "https://www.desiringgod.org/blog.rss",
]


def fetch_verses():
    """Fetch entries from all RSS feeds."""
    entries = []
    for url in RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:
                entries.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "link": entry.get("link", ""),
                })
        except Exception as e:
            print(f"  Warning: Failed to fetch {url}: {e}")

    if not entries:
        print("Error: All RSS feeds failed")
        sys.exit(1)

    return entries


def build_prompt(entries, used_references=None):
    """Build prompt for Gemma 4 to select a verse and generate content."""
    entries_text = "\n".join(
        f"- {e['title']}: {e['summary'][:200]}"
        for e in entries
    )

    exclusion = ""
    if used_references:
        refs = ", ".join(used_references)
        exclusion = f"\n\nDo NOT select any of these already-used references: {refs}. Choose a completely different verse."

    return f"""You are a devotional content creator for YouTube Shorts. Below are today's Bible-related articles and devotionals.

ARTICLES:
{entries_text}

YOUR TASK:
1. Select the most inspiring verse or passage from the articles above
2. Generate a 30-second devotional script (5 sentences)
3. Create 5 short captions (one per scene, max 8 words each)
4. Create 5 detailed image prompts for photorealistic biblical scenes
5. Create a music prompt for calm devotional background music

Each image prompt MUST start with "RAW photo," and include: the scene description, "cinematic, photorealistic, masterpiece, best quality, ultra detailed, 8k" quality tags, and mood/lighting descriptors.

RESPOND WITH ONLY THIS JSON (no other text):
{{
  "selected_verse": "the exact verse text",
  "reference": "Book Chapter:Verse",
  "script": "30 second devotional reflection in 5 sentences",
  "captions": [
    "caption for scene 1 (max 8 words)",
    "caption for scene 2 (max 8 words)",
    "caption for scene 3 (max 8 words)",
    "caption for scene 4 (max 8 words)",
    "caption for scene 5 (max 8 words)"
  ],
  "image_prompts": [
    "RAW photo, [detailed scene 1], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 2], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 3], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 4], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 5], cinematic, photorealistic, masterpiece, 8k"
  ],
  "music_prompt": "calm orchestral music, peaceful devotional, soft strings, cinematic"
}}{exclusion}"""


def extract_json(text):
    """Extract JSON from LLM response, handling markdown fences."""
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("No valid JSON found in LLM response")


def validate_job(job):
    """Validate the job JSON has all required fields with correct structure."""
    required = ["selected_verse", "reference", "script", "captions", "image_prompts", "music_prompt"]
    for field in required:
        if field not in job:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(job["captions"], list):
        raise ValueError("captions must be a list")
    if not isinstance(job["image_prompts"], list):
        raise ValueError("image_prompts must be a list")

    if len(job["captions"]) != 5:
        raise ValueError(f"Expected 5 captions, got {len(job['captions'])}")

    if len(job["image_prompts"]) != 5:
        raise ValueError(f"Expected 5 image prompts, got {len(job['image_prompts'])}")


def generate_job(entries, used_references):
    """Call Gemma and return a validated job dict. Retries once on JSON parse failure."""
    prompt = build_prompt(entries, used_references)

    response = ollama.generate(
        model="gemma4:e4b-it-q8_0",
        prompt=prompt,
        format="json",
    )

    try:
        job = extract_json(response["response"])
    except (json.JSONDecodeError, ValueError) as e:
        print(f"  First attempt failed: {e}")
        print("  Retrying with stricter prompt...")
        retry_prompt = (
            prompt
            + "\n\nCRITICAL: Respond with ONLY the JSON object. "
            "No markdown fences, no explanation, no text before or after. Just the raw JSON."
        )
        response = ollama.generate(
            model="gemma4:e4b-it-q8_0",
            prompt=retry_prompt,
            format="json",
        )
        job = extract_json(response["response"])

    validate_job(job)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1, help="Number of job files to generate")
    args = parser.parse_args()

    # Clean stale job files from previous runs
    os.makedirs(JOBS_DIR, exist_ok=True)
    for stale in glob.glob(os.path.join(JOBS_DIR, "job_*.json")):
        os.remove(stale)

    print("Step 1: Fetching RSS feeds...")
    entries = fetch_verses()
    print(f"  Found {len(entries)} entries")

    used_references = []
    for i in range(1, args.count + 1):
        print(f"\nStep 1: Generating script {i}/{args.count} with Gemma 4...")
        try:
            job = generate_job(entries, used_references)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error: Could not get valid JSON from Gemma after 2 attempts for job {i}: {e}")
            sys.exit(1)

        used_references.append(job["reference"])

        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        with open(job_file, "w") as f:
            json.dump(job, f, indent=2)

        print(f"  Saved {job_file}")
        print(f"  Verse: {job['reference']} — {job['selected_verse'][:60]}...")

    print(f"\nStep 1: Done. Generated {args.count} job file(s).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_step1.py -v
```

Expected:
```
PASSED tests/test_step1.py::test_build_prompt_no_exclusions
PASSED tests/test_step1.py::test_build_prompt_with_exclusions
PASSED tests/test_step1.py::test_build_prompt_exclusions_at_end
```

- [ ] **Step 5: Commit**

```bash
git add step1_gemma.py tests/test_step1.py
git commit -m "feat: step1 generates N job files with verse exclusion tracking"
```

---

## Task 3: Update `step2_flux.py` — load FLUX once, loop N jobs

**Files:**
- Modify: `step2_flux.py`

- [ ] **Step 1: Implement changes in `step2_flux.py`**

Replace the entire file:

```python
"""Step 2: Generate 5 biblical scene images per job using FLUX Schnell."""

import argparse
import json
import os
import shutil
import sys
from stable_diffusion_cpp import StableDiffusion

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
FLUX_DIR = os.path.join(BASE_DIR, "flux")
MODELS_DIR = os.path.join(BASE_DIR, "models", "flux")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()

    # Clean stale flux job dirs
    for stale in os.listdir(FLUX_DIR) if os.path.exists(FLUX_DIR) else []:
        stale_path = os.path.join(FLUX_DIR, stale)
        if os.path.isdir(stale_path) and stale.startswith("job_"):
            shutil.rmtree(stale_path)

    # Verify all job files exist before loading the model
    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        if not os.path.exists(job_file):
            print(f"Error: {job_file} not found. Run step1_gemma.py first.")
            sys.exit(1)

    print("Step 2: Loading FLUX Schnell model...")
    sd = StableDiffusion(
        diffusion_model_path=os.path.join(MODELS_DIR, "flux1-schnell-Q4_K_S.gguf"),
        t5xxl_path=os.path.join(MODELS_DIR, "t5-v1_1-xxl-encoder-Q4_K_M.gguf"),
        vae_path=os.path.join(MODELS_DIR, "ae.safetensors"),
        n_threads=16,
        verbose=True,
    )

    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        with open(job_file) as f:
            job = json.load(f)

        job_flux_dir = os.path.join(FLUX_DIR, f"job_{i}")
        os.makedirs(job_flux_dir, exist_ok=True)

        print(f"\nStep 2: Generating images for job {i}/{args.count}...")
        for j, prompt in enumerate(job["image_prompts"]):
            print(f"  Image {j + 1}/5...")
            images = sd.generate_image(
                prompt=prompt,
                negative_prompt="cartoon, anime, blurry, ugly, watermark, low quality, deformed, text, logo, oversaturated",
                width=576,
                height=1024,
                sample_steps=8,
                cfg_scale=1.0,
                guidance=3.5,
                sample_method="euler",
                scheduler="discrete",
                seed=42 + (i * 10) + j,
                slg_scale=0.5,
                skip_layers=[7, 8, 9],
                skip_layer_start=0.01,
                skip_layer_end=0.2,
                vae_tiling=False,
                upscale_factor=1,
            )
            output_path = os.path.join(job_flux_dir, f"scene_{j + 1}.png")
            images[0].save(output_path)
            print(f"  Saved {output_path}")

    print(f"\nStep 2: All images generated for {args.count} job(s).")


if __name__ == "__main__":
    main()
```

Note: seed uses `42 + (i * 10) + j` so each job gets unique seeds (job 1: 42-46, job 2: 52-56, etc.).

- [ ] **Step 2: Verify syntax**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui python -c "import ast; ast.parse(open('step2_flux.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add step2_flux.py
git commit -m "feat: step2 loads FLUX once and generates images for N jobs"
```

---

## Task 4: Update `step3_musicgen.py` — load MusicGen once, loop N jobs

**Files:**
- Modify: `step3_musicgen.py`

- [ ] **Step 1: Implement changes in `step3_musicgen.py`**

Replace the entire file:

```python
"""Step 3: Generate 30s devotional background music per job using MusicGen."""

import argparse
import glob
import json
import os
import sys
import torch
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()

    # Clean stale audio tracks
    os.makedirs(AUDIO_DIR, exist_ok=True)
    for stale in glob.glob(os.path.join(AUDIO_DIR, "track_*.wav")):
        os.remove(stale)

    # Verify all job files exist before loading model
    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        if not os.path.exists(job_file):
            print(f"Error: {job_file} not found. Run step1_gemma.py first.")
            sys.exit(1)

    print("Step 3: Loading MusicGen model...")
    torch.set_num_threads(16)
    model = MusicGen.get_pretrained("facebook/musicgen-small")
    model.set_generation_params(
        duration=30,
        temperature=1.0,
        top_k=250,
        top_p=0.0,
        cfg_coef=3.0,
    )

    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        with open(job_file) as f:
            job = json.load(f)

        music_prompt = job["music_prompt"]
        print(f'\nStep 3: Generating music for job {i}/{args.count} — "{music_prompt[:60]}..."')

        wav = model.generate([music_prompt])

        output_path = os.path.join(AUDIO_DIR, f"track_{i}")
        audio_write(output_path, wav[0].cpu(), model.sample_rate, strategy="loudness")
        print(f"  Saved {output_path}.wav")

    print(f"\nStep 3: Done. Generated {args.count} audio track(s).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify syntax**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui python -c "import ast; ast.parse(open('step3_musicgen.py').read()); print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add step3_musicgen.py
git commit -m "feat: step3 loads MusicGen once and generates audio for N jobs"
```

---

## Task 5: Update `step4_assemble.py` — loop N jobs with per-job output dirs

**Files:**
- Modify: `step4_assemble.py`
- Create: `tests/test_step4.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_step4.py`:

```python
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_get_job_paths_job1():
    """get_job_paths returns correct paths for job index 1."""
    from step4_assemble import get_job_paths

    paths = get_job_paths("/base", 1)
    assert paths["job_file"] == "/base/jobs/job_1.json"
    assert paths["flux_dir"] == "/base/flux/job_1"
    assert paths["audio_file"] == "/base/audio/track_1.wav"
    assert paths["job_output_dir"] == "/base/output/job_1"
    assert paths["final_output"] == "/base/output/final_short_1.mp4"


def test_get_job_paths_job3():
    """get_job_paths returns correct paths for job index 3."""
    from step4_assemble import get_job_paths

    paths = get_job_paths("/base", 3)
    assert paths["job_file"] == "/base/jobs/job_3.json"
    assert paths["flux_dir"] == "/base/flux/job_3"
    assert paths["audio_file"] == "/base/audio/track_3.wav"
    assert paths["job_output_dir"] == "/base/output/job_3"
    assert paths["final_output"] == "/base/output/final_short_3.mp4"
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_step4.py -v
```

Expected: `ImportError` — `get_job_paths` doesn't exist yet.

- [ ] **Step 3: Implement changes in `step4_assemble.py`**

Replace the entire file:

```python
"""Step 4: Assemble final YouTube Shorts — Ken Burns + captions + background music via FFmpeg."""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
FLUX_DIR = os.path.join(BASE_DIR, "flux")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Ken Burns effects — alternating zoom/pan for visual variety
EFFECTS = [
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='if(lte(zoom,1.0),1.3,zoom-0.0008)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)+(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)-(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
]


def get_job_paths(base_dir, job_idx):
    """Return all file paths for a given job index."""
    return {
        "job_file": os.path.join(base_dir, "jobs", f"job_{job_idx}.json"),
        "flux_dir": os.path.join(base_dir, "flux", f"job_{job_idx}"),
        "audio_file": os.path.join(base_dir, "audio", f"track_{job_idx}.wav"),
        "job_output_dir": os.path.join(base_dir, "output", f"job_{job_idx}"),
        "final_output": os.path.join(base_dir, "output", f"final_short_{job_idx}.mp4"),
    }


def assemble_video(job_idx):
    """Assemble one final video for the given job index."""
    paths = get_job_paths(BASE_DIR, job_idx)

    print(f"\nStep 4: Assembling video {job_idx}...")

    with open(paths["job_file"]) as f:
        job = json.load(f)

    captions = job["captions"]
    if len(captions) != 5:
        print(f"Error: Expected 5 captions, got {len(captions)}")
        sys.exit(1)

    for i in range(1, 6):
        img = os.path.join(paths["flux_dir"], f"scene_{i}.png")
        if not os.path.exists(img):
            print(f"Error: Missing image {img}")
            sys.exit(1)

    if not os.path.exists(paths["audio_file"]):
        print(f"Error: Missing audio {paths['audio_file']}")
        sys.exit(1)

    os.makedirs(paths["job_output_dir"], exist_ok=True)

    # Phase 1: Generate individual clips with Ken Burns + captions
    clips = []
    for i in range(5):
        image = os.path.join(paths["flux_dir"], f"scene_{i + 1}.png")
        clip_path = os.path.join(paths["job_output_dir"], f"clip_{i + 1}.mp4")
        clips.append(clip_path)

        safe_caption = captions[i].replace("'", "\\'")

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", image,
            "-vf", (
                f"{EFFECTS[i]},"
                f"drawtext=text='{safe_caption}':"
                f"fontcolor=white:"
                f"fontsize=40:"
                f"borderw=3:"
                f"bordercolor=black:"
                f"x=(w-text_w)/2:"
                f"y=h-150:"
                f"alpha='if(lt(t,0.5),t/0.5,if(gt(t,4.5),(5-t)/0.5,1))'"
            ),
            "-t", "5",
            "-r", "25",
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "slow",
            "-pix_fmt", "yuv420p",
            clip_path,
        ]

        print(f"  Generating clip {i + 1}/5...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error: FFmpeg failed for clip {i + 1}")
            print(result.stderr)
            sys.exit(1)

    # Phase 2: Concat demuxer file
    concat_file = os.path.join(paths["job_output_dir"], "concat.txt")
    with open(concat_file, "w") as f:
        for clip in clips:
            f.write(f"file '{clip}'\n")

    # Phase 3: Concatenate clips
    joined = os.path.join(paths["job_output_dir"], "joined.mp4")
    print("  Concatenating clips...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_file,
        "-c", "copy",
        joined,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print("Error: FFmpeg concat failed")
        print(result.stderr)
        sys.exit(1)

    # Phase 4: Mix background music at 30% volume with fade in/out
    print("  Mixing background music...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", joined,
        "-i", paths["audio_file"],
        "-filter_complex",
        "[1:a]volume=0.3,afade=t=in:d=2,afade=t=out:st=23:d=2[music]",
        "-map", "0:v",
        "-map", "[music]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        paths["final_output"],
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print("Error: FFmpeg audio mix failed")
        print(result.stderr)
        sys.exit(1)

    print(f"  Done: {paths['final_output']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()

    # Clean stale output dirs and final videos
    if os.path.exists(OUTPUT_DIR):
        for stale in os.listdir(OUTPUT_DIR):
            stale_path = os.path.join(OUTPUT_DIR, stale)
            if os.path.isdir(stale_path) and stale.startswith("job_"):
                shutil.rmtree(stale_path)
            elif stale.startswith("final_short_") and stale.endswith(".mp4"):
                os.remove(stale_path)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i in range(1, args.count + 1):
        assemble_video(i)

    print(f"\nStep 4: Done. Assembled {args.count} video(s).")
    for i in range(1, args.count + 1):
        paths = get_job_paths(BASE_DIR, i)
        print(f"  Video {i}: {paths['final_output']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/test_step4.py -v
```

Expected:
```
PASSED tests/test_step4.py::test_get_job_paths_job1
PASSED tests/test_step4.py::test_get_job_paths_job3
```

- [ ] **Step 5: Commit**

```bash
git add step4_assemble.py tests/test_step4.py
git commit -m "feat: step4 assembles N videos with per-job output dirs"
```

---

## Task 6: Run all tests and smoke-test single-video default

**Files:** (none — verification only)

- [ ] **Step 1: Run the full test suite**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui pytest tests/ -v
```

Expected: all 7 tests pass.

- [ ] **Step 2: Verify `--help` output looks correct**

```bash
cd /home/aibel/Documents/Code/Youtube
conda run -n comfyui python pipeline.py --help
```

Expected output includes:
```
--count COUNT   Number of videos to generate
--from FROM_STEP
```

- [ ] **Step 3: Verify step scripts accept --count**

```bash
conda run -n comfyui python step1_gemma.py --help
conda run -n comfyui python step2_flux.py --help
conda run -n comfyui python step3_musicgen.py --help
conda run -n comfyui python step4_assemble.py --help
```

Each should show `--count COUNT` in the output without errors.

- [ ] **Step 4: Commit**

```bash
git add .
git commit -m "test: verify multi-video pipeline CLI and test suite"
```
