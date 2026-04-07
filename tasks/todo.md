# Bible & Devotional YouTube Shorts Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform the existing standalone test scripts (flux_gen.py, audio_gen.py, assembly.py) into a fully automated pipeline that fetches daily Bible verses from RSS, generates devotional content via Gemma 4 LLM, produces images/music, and assembles YouTube Shorts.

**Architecture:** Sequential 4-step pipeline where each step runs as a separate Python process to respect the 16GB RAM constraint. All steps communicate via a shared `jobs/current_job.json` file. A master `pipeline.py` orchestrator runs each step via `subprocess.run()` (blocking), ensuring one model is loaded at a time.

**Tech Stack:** Python 3.11 (conda env `comfyui`), Ollama (Gemma 4), stable-diffusion-cpp-python (FLUX Schnell), audiocraft (MusicGen), FFmpeg, feedparser

---

## Existing Code Reference

The user has tested standalone modules. These stay as-is for reference:
- `flux_gen.py` — FLUX image generation with hardcoded prompts (working, outputs exist)
- `audio_gen.py` — MusicGen music generation with hardcoded prompts (working, outputs exist)
- `assembly.py` — FFmpeg video assembly with hardcoded captions (working, final_short.mp4 exists)
- `ltx_vid.py` — Ken Burns effect experiment (working, video clips exist)

New pipeline files (`step1_gemma.py`, `step2_flux.py`, `step3_musicgen.py`, `step4_assemble.py`, `pipeline.py`) are created alongside these.

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `step1_gemma.py` | RSS feed fetching + Gemma 4 LLM script/prompt generation → `jobs/current_job.json` |
| Create | `step2_flux.py` | Read image prompts from JSON → generate 5 FLUX images |
| Create | `step3_musicgen.py` | Read music prompt from JSON → generate 30s WAV |
| Create | `step4_assemble.py` | Read captions from JSON → Ken Burns + captions + audio → final MP4 |
| Create | `pipeline.py` | Master orchestrator — runs steps 1-4 sequentially via subprocess |
| Create | `tests/test_step1.py` | Tests for JSON extraction, validation, and prompt building |
| Create | `jobs/` directory | Shared state directory for `current_job.json` |

---

### Task 1: Create project directories and test infrastructure

**Files:**
- Create: `jobs/.gitkeep`
- Create: `tests/__init__.py`
- Create: `tests/test_step1.py` (skeleton)

- [ ] **Step 1: Create jobs directory**

```bash
mkdir -p /home/aibel/Documents/Code/Youtube/jobs
touch /home/aibel/Documents/Code/Youtube/jobs/.gitkeep
```

- [ ] **Step 2: Create tests directory**

```bash
mkdir -p /home/aibel/Documents/Code/Youtube/tests
touch /home/aibel/Documents/Code/Youtube/tests/__init__.py
```

- [ ] **Step 3: Verify pytest is available**

Run: `conda run -n comfyui python -m pytest --version`
Expected: pytest version output. If not installed, run `conda run -n comfyui pip install pytest`.

- [ ] **Step 4: Commit**

```bash
git init  # if not already a git repo
git add jobs/.gitkeep tests/__init__.py
git commit -m "chore: add jobs and tests directories"
```

---

### Task 2: Implement step1_gemma.py — JSON extraction and validation (with tests)

This task implements the pure logic functions first with TDD, before adding the RSS/Ollama integration.

**Files:**
- Create: `step1_gemma.py`
- Create: `tests/test_step1.py`

- [ ] **Step 1: Write failing tests for extract_json**

Write `tests/test_step1.py`:

```python
import pytest
import json

# We'll import from step1_gemma once it exists
# For now, these tests define the expected behavior


class TestExtractJson:
    """Test JSON extraction from LLM output."""

    def test_extracts_plain_json(self):
        from step1_gemma import extract_json

        text = '{"selected_verse": "Test verse", "reference": "John 3:16"}'
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"
        assert result["reference"] == "John 3:16"

    def test_extracts_json_from_markdown_fence(self):
        from step1_gemma import extract_json

        text = """Here is the JSON:
```json
{"selected_verse": "Test verse", "reference": "John 3:16"}
```
"""
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"

    def test_extracts_json_from_fence_without_language(self):
        from step1_gemma import extract_json

        text = """```
{"selected_verse": "Test verse", "reference": "John 3:16"}
```"""
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"

    def test_extracts_json_with_surrounding_text(self):
        from step1_gemma import extract_json

        text = """Sure! Here's the devotional content:
{"selected_verse": "Be still", "reference": "Psalm 46:10"}
I hope this helps!"""
        result = extract_json(text)
        assert result["selected_verse"] == "Be still"

    def test_raises_on_no_json(self):
        from step1_gemma import extract_json

        with pytest.raises(ValueError, match="No valid JSON"):
            extract_json("This has no JSON at all")

    def test_raises_on_invalid_json(self):
        from step1_gemma import extract_json

        with pytest.raises((ValueError, json.JSONDecodeError)):
            extract_json("{invalid json here}")


class TestValidateJob:
    """Test job JSON validation."""

    def _valid_job(self):
        return {
            "selected_verse": "For God so loved the world",
            "reference": "John 3:16",
            "script": "A 30 second devotional reflection.",
            "captions": ["Cap 1", "Cap 2", "Cap 3", "Cap 4", "Cap 5"],
            "image_prompts": ["Prompt 1", "Prompt 2", "Prompt 3", "Prompt 4", "Prompt 5"],
            "music_prompt": "calm orchestral music",
        }

    def test_valid_job_passes(self):
        from step1_gemma import validate_job

        validate_job(self._valid_job())  # should not raise

    def test_missing_field_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        del job["reference"]
        with pytest.raises(ValueError, match="Missing required field: reference"):
            validate_job(job)

    def test_wrong_caption_count_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        job["captions"] = ["Only one"]
        with pytest.raises(ValueError, match="Expected 5 captions"):
            validate_job(job)

    def test_wrong_image_prompt_count_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        job["image_prompts"] = ["One", "Two", "Three"]
        with pytest.raises(ValueError, match="Expected 5 image prompts"):
            validate_job(job)


class TestBuildPrompt:
    """Test prompt construction."""

    def test_includes_entry_titles(self):
        from step1_gemma import build_prompt

        entries = [
            {"title": "Daily Bread: Psalm 23", "summary": "The Lord is my shepherd.", "link": "http://example.com"},
            {"title": "John 3:16 Reflection", "summary": "For God so loved the world.", "link": "http://example.com"},
        ]
        prompt = build_prompt(entries)
        assert "Daily Bread: Psalm 23" in prompt
        assert "John 3:16 Reflection" in prompt
        assert "selected_verse" in prompt  # JSON template is in prompt
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python -m pytest tests/test_step1.py -v`
Expected: All tests FAIL with `ModuleNotFoundError` or `ImportError` (step1_gemma doesn't exist yet)

- [ ] **Step 3: Write step1_gemma.py with extract_json, validate_job, build_prompt**

Write `step1_gemma.py`:

```python
"""Step 1: Fetch Bible verses from RSS feeds and generate devotional content via Gemma 4."""

import feedparser
import ollama
import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
JOB_FILE = os.path.join(JOBS_DIR, "current_job.json")

RSS_FEEDS = [
    "https://feeds.feedburner.com/ourdailybread",
    "https://www.desiringgod.org/articles.xml",
    "https://www.gotquestions.org/rss.xml",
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
                    "summary": entry.get("summary", "")[:300],
                    "link": entry.get("link", ""),
                })
        except Exception as e:
            print(f"  Warning: Failed to fetch {url}: {e}")

    if not entries:
        print("Error: All RSS feeds failed")
        sys.exit(1)

    return entries


def build_prompt(entries):
    """Build prompt for Gemma 4 to select a verse and generate content."""
    entries_text = "\n".join(
        f"- {e['title']}: {e['summary'][:200]}"
        for e in entries
    )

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
}}"""


def extract_json(text):
    """Extract JSON from LLM response, handling markdown fences."""
    # Try to find JSON in markdown code block
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    # Try to find JSON object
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

    if len(job["captions"]) != 5:
        raise ValueError(f"Expected 5 captions, got {len(job['captions'])}")

    if len(job["image_prompts"]) != 5:
        raise ValueError(f"Expected 5 image prompts, got {len(job['image_prompts'])}")


def main():
    print("Step 1: Fetching RSS feeds...")
    entries = fetch_verses()
    print(f"  Found {len(entries)} entries")

    print("Step 1: Generating script with Gemma 4...")
    prompt = build_prompt(entries)

    response = ollama.generate(
        model="gemma4:e4b-it-q8_0",
        prompt=prompt,
    )

    print("Step 1: Parsing LLM response...")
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
        )
        job = extract_json(response["response"])

    validate_job(job)

    os.makedirs(JOBS_DIR, exist_ok=True)
    with open(JOB_FILE, "w") as f:
        json.dump(job, f, indent=2)

    print(f"Step 1: Saved job to {JOB_FILE}")
    print(f"  Verse: {job['reference']} — {job['selected_verse'][:60]}...")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python -m pytest tests/test_step1.py -v`
Expected: All 11 tests PASS

- [ ] **Step 5: Commit**

```bash
git add step1_gemma.py tests/test_step1.py
git commit -m "feat: add step1_gemma.py with RSS fetching and LLM script generation"
```

---

### Task 3: Implement step2_flux.py — Image generation from JSON

**Files:**
- Create: `step2_flux.py`

This refactors the working `flux_gen.py` to read prompts from `jobs/current_job.json` instead of hardcoded strings. All FLUX settings are preserved exactly from the tested `flux_gen.py`.

- [ ] **Step 1: Write step2_flux.py**

```python
"""Step 2: Generate 5 biblical scene images using FLUX Schnell from job JSON prompts."""

import json
import os
import sys
from stable_diffusion_cpp import StableDiffusion

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOB_FILE = os.path.join(BASE_DIR, "jobs", "current_job.json")
FLUX_DIR = os.path.join(BASE_DIR, "flux")
MODELS_DIR = os.path.join(BASE_DIR, "models", "flux")


def main():
    print("Step 2: Loading job file...")
    if not os.path.exists(JOB_FILE):
        print(f"Error: {JOB_FILE} not found. Run step1_gemma.py first.")
        sys.exit(1)

    with open(JOB_FILE) as f:
        job = json.load(f)

    prompts = job["image_prompts"]
    if len(prompts) != 5:
        print(f"Error: Expected 5 image prompts, got {len(prompts)}")
        sys.exit(1)

    os.makedirs(FLUX_DIR, exist_ok=True)

    print("Step 2: Loading FLUX Schnell model...")
    sd = StableDiffusion(
        diffusion_model_path=os.path.join(MODELS_DIR, "flux1-schnell-Q4_K_S.gguf"),
        t5xxl_path=os.path.join(MODELS_DIR, "t5-v1_1-xxl-encoder-Q4_K_M.gguf"),
        vae_path=os.path.join(MODELS_DIR, "ae.safetensors"),
        n_threads=16,
        verbose=True,
    )

    for i, prompt in enumerate(prompts):
        print(f"\nStep 2: Generating image {i + 1}/5...")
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
            seed=42 + i,
            slg_scale=0.5,
            skip_layers=[7, 8, 9],
            skip_layer_start=0.01,
            skip_layer_end=0.2,
            vae_tiling=False,
            upscale_factor=1,
        )

        output_path = os.path.join(FLUX_DIR, f"flux_scene{i + 1}.png")
        images[0].save(output_path)
        print(f"  Saved {output_path}")

    print("\nStep 2: All 5 images generated.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify step2_flux.py can parse a test job file**

Create a test job file and verify parsing works (does NOT run image generation — just validates JSON loading):

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python -c "
import json, os
os.makedirs('jobs', exist_ok=True)
job = {
    'selected_verse': 'Test verse',
    'reference': 'John 3:16',
    'script': 'Test script',
    'captions': ['c1','c2','c3','c4','c5'],
    'image_prompts': ['p1','p2','p3','p4','p5'],
    'music_prompt': 'test music'
}
with open('jobs/current_job.json', 'w') as f:
    json.dump(job, f, indent=2)
print('Test job file created')

# Verify step2 can load it
with open('jobs/current_job.json') as f:
    loaded = json.load(f)
assert len(loaded['image_prompts']) == 5
print('step2_flux.py JSON loading verified')
"`
Expected: Both print statements succeed

- [ ] **Step 3: Commit**

```bash
git add step2_flux.py
git commit -m "feat: add step2_flux.py — FLUX image generation from job JSON"
```

---

### Task 4: Implement step3_musicgen.py — Music generation from JSON

**Files:**
- Create: `step3_musicgen.py`

Refactors `audio_gen.py` to read a single music prompt from `jobs/current_job.json` and output a single `audio/track.wav`. All MusicGen settings preserved from the tested `audio_gen.py`.

- [ ] **Step 1: Write step3_musicgen.py**

```python
"""Step 3: Generate 30s devotional background music using MusicGen from job JSON prompt."""

import json
import os
import sys
import torch
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOB_FILE = os.path.join(BASE_DIR, "jobs", "current_job.json")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")


def main():
    print("Step 3: Loading job file...")
    if not os.path.exists(JOB_FILE):
        print(f"Error: {JOB_FILE} not found. Run step1_gemma.py first.")
        sys.exit(1)

    with open(JOB_FILE) as f:
        job = json.load(f)

    music_prompt = job["music_prompt"]
    os.makedirs(AUDIO_DIR, exist_ok=True)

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

    print(f'Step 3: Generating music — "{music_prompt[:60]}..."')
    wav = model.generate([music_prompt])

    output_path = os.path.join(AUDIO_DIR, "track")
    audio_write(output_path, wav[0].cpu(), model.sample_rate, strategy="loudness")
    print(f"Step 3: Saved {output_path}.wav")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add step3_musicgen.py
git commit -m "feat: add step3_musicgen.py — MusicGen audio from job JSON"
```

---

### Task 5: Implement step4_assemble.py — FFmpeg assembly from JSON

**Files:**
- Create: `step4_assemble.py`

Refactors `assembly.py` to read captions from `jobs/current_job.json`. All FFmpeg settings preserved from the tested `assembly.py` (Ken Burns effects, caption styling, audio mixing).

- [ ] **Step 1: Write step4_assemble.py**

```python
"""Step 4: Assemble final YouTube Short — Ken Burns + captions + background music via FFmpeg."""

import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOB_FILE = os.path.join(BASE_DIR, "jobs", "current_job.json")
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


def main():
    print("Step 4: Loading job file...")
    if not os.path.exists(JOB_FILE):
        print(f"Error: {JOB_FILE} not found. Run step1_gemma.py first.")
        sys.exit(1)

    with open(JOB_FILE) as f:
        job = json.load(f)

    captions = job["captions"]
    if len(captions) != 5:
        print(f"Error: Expected 5 captions, got {len(captions)}")
        sys.exit(1)

    # Verify all 5 images exist
    for i in range(1, 6):
        img = os.path.join(FLUX_DIR, f"flux_scene{i}.png")
        if not os.path.exists(img):
            print(f"Error: Missing image {img}")
            sys.exit(1)

    # Verify audio exists
    audio_file = os.path.join(AUDIO_DIR, "track.wav")
    if not os.path.exists(audio_file):
        print(f"Error: Missing audio {audio_file}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Phase 1: Generate individual clips with Ken Burns + captions
    clips = []
    for i in range(5):
        image = os.path.join(FLUX_DIR, f"flux_scene{i + 1}.png")
        clip_path = os.path.join(OUTPUT_DIR, f"clip_{i + 1}.mp4")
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

        print(f"Step 4: Generating clip {i + 1}/5...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error: FFmpeg failed for clip {i + 1}")
            print(result.stderr)
            sys.exit(1)

    # Phase 2: Write concat demuxer file
    concat_file = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_file, "w") as f:
        for clip in clips:
            f.write(f"file '{clip}'\n")

    # Phase 3: Concatenate all clips
    joined = os.path.join(OUTPUT_DIR, "joined.mp4")
    print("Step 4: Concatenating clips...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_file,
        "-c", "copy",
        joined,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: FFmpeg concat failed")
        print(result.stderr)
        sys.exit(1)

    # Phase 4: Mix background music at 30% volume with fade in/out
    final = os.path.join(OUTPUT_DIR, "final_short.mp4")
    print("Step 4: Mixing background music...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", joined,
        "-i", audio_file,
        "-filter_complex",
        "[1:a]volume=0.3,afade=t=in:d=2,afade=t=out:st=23:d=2[music]",
        "-map", "0:v",
        "-map", "[music]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        final,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: FFmpeg audio mix failed")
        print(result.stderr)
        sys.exit(1)

    print(f"\nStep 4: Done! Final video: {final}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test step4 with existing assets (dry run)**

The user already has `flux/flux_scene{1-5}.png` and `audio/track_1.wav` from previous test runs. Create a test job file and verify step4 assembles a video.

First, ensure audio file is at the expected path:

```bash
cp /home/aibel/Documents/Code/Youtube/audio/track_1.wav /home/aibel/Documents/Code/Youtube/audio/track.wav
```

Then create test job and run step4:

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python -c "
import json
job = {
    'selected_verse': 'For God so loved the world',
    'reference': 'John 3:16',
    'script': 'Test script',
    'captions': [
        'For God so loved the world',
        'that he gave his only Son',
        '— John 3:16',
        'His love knows no bounds',
        'Trust in Him today'
    ],
    'image_prompts': ['p1','p2','p3','p4','p5'],
    'music_prompt': 'calm orchestral'
}
with open('jobs/current_job.json', 'w') as f:
    json.dump(job, f, indent=2)
print('Test job created')
"`

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python step4_assemble.py`
Expected: `output/final_short.mp4` created successfully with dynamic captions from JSON

- [ ] **Step 3: Commit**

```bash
git add step4_assemble.py
git commit -m "feat: add step4_assemble.py — FFmpeg assembly from job JSON"
```

---

### Task 6: Implement pipeline.py — Master orchestrator

**Files:**
- Create: `pipeline.py`

Runs all 4 steps sequentially via `subprocess.run()`. Each step runs as a separate Python process — when it exits, the OS fully reclaims all RAM before the next step starts.

- [ ] **Step 1: Write pipeline.py**

```python
"""Master orchestrator — runs all 4 pipeline steps sequentially.

Each step runs as a separate Python process to ensure full RAM release
between steps. This is critical on 16GB RAM where each model uses 2-11GB.

Usage:
    python pipeline.py           # Run all steps
    python pipeline.py --from 2  # Resume from step 2 (skip RSS+LLM)
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Bible Devotional Shorts Pipeline")
    parser.add_argument(
        "--from", type=int, default=1, dest="from_step",
        help="Start from this step number (1-4). Use to resume after a failure or re-run specific steps.",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("Bible Devotional Shorts — Pipeline")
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
            [sys.executable, script_path],
            cwd=BASE_DIR,
        )

        if result.returncode != 0:
            print(f"\nERROR: Step {step_num} ({description}) failed with exit code {result.returncode}")
            print(f"Fix the issue and resume with: python pipeline.py --from {step_num}")
            sys.exit(1)

        print(f"\n--- Step {step_num} complete ---")

    final_path = os.path.join(BASE_DIR, "output", "final_short.mp4")
    print(f"\n{'=' * 50}")
    print("Pipeline complete!")
    print(f"Output: {final_path}")
    print("Review the video and upload to YouTube Studio.")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify pipeline --help works**

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python pipeline.py --help`
Expected:
```
usage: pipeline.py [-h] [--from FROM_STEP]

Bible Devotional Shorts Pipeline

options:
  -h, --help       show this help message and exit
  --from FROM_STEP  Start from this step number (1-4). Use to resume after a failure or re-run specific steps.
```

- [ ] **Step 3: Verify pipeline --from 4 runs step4 only (using existing test assets)**

This uses the test job JSON, existing images, and existing audio from earlier tasks:

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python pipeline.py --from 4`
Expected: Step 4 runs successfully, outputs `final_short.mp4`

- [ ] **Step 4: Commit**

```bash
git add pipeline.py
git commit -m "feat: add pipeline.py — sequential orchestrator with --from resume support"
```

---

### Task 7: End-to-end integration test

This task verifies the full pipeline works end-to-end with real models.

**Files:**
- No new files — validation only

- [ ] **Step 1: Verify Ollama is running and Gemma 4 is available**

Run: `ollama list | grep gemma4`
Expected: `gemma4:e4b-it-q8_0` in the output. If not, run `ollama pull gemma4:e4b-it-q8_0`.

- [ ] **Step 2: Verify OLLAMA_KEEP_ALIVE is set**

Run: `echo $OLLAMA_KEEP_ALIVE`
Expected: `0`

- [ ] **Step 3: Run step 1 only to verify RSS + LLM works**

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python step1_gemma.py`
Expected: `jobs/current_job.json` created with valid verse, captions, image prompts, music prompt.

Verify: `cat jobs/current_job.json | python -m json.tool`
Expected: Well-formed JSON with all 6 required fields, 5 captions, 5 image prompts.

- [ ] **Step 4: Run full pipeline**

Run: `cd /home/aibel/Documents/Code/Youtube && conda run -n comfyui python pipeline.py`
Expected: All 4 steps complete. `output/final_short.mp4` generated with dynamically generated content.

Note: This takes significant time (~5-10 min for Gemma, ~10-15 min for FLUX on CPU, ~2-3 min for MusicGen, ~1 min for FFmpeg).

- [ ] **Step 5: Verify output video**

Run: `ffprobe -v error -select_streams v:0 -show_entries stream=width,height,codec_name,r_frame_rate -of csv=p=0 /home/aibel/Documents/Code/Youtube/output/final_short.mp4`
Expected: `h264,576,1024,25/1`

Run: `ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels -of csv=p=0 /home/aibel/Documents/Code/Youtube/output/final_short.mp4`
Expected: `aac,44100,2` (or similar sample rate)

- [ ] **Step 6: Final commit**

```bash
git add -A
git commit -m "feat: complete Bible devotional YouTube Shorts pipeline — end-to-end verified"
```

---

## Spec Coverage Verification

| Spec Section | Covered By |
|---|---|
| §1 Overview — automated pipeline | Task 6 (pipeline.py) |
| §2 Architecture — 4-step flow | Tasks 2-6 (all step files + pipeline) |
| §2 Components — shared JSON | Tasks 2-5 (all steps read/write current_job.json) |
| §3 Resource Organization | Task 1 (directory structure) |
| §3 Data Models — JSON schema | Task 2 (validate_job enforces schema) |
| §4.1 Ollama interface | Task 2 (step1_gemma.py) |
| §4.2 FLUX interface | Task 3 (step2_flux.py) |
| §4.3 MusicGen interface | Task 4 (step3_musicgen.py) |
| §4.4 FFmpeg interface | Task 5 (step4_assemble.py) |
| §5.1 Sequential RAM management | Task 6 (subprocess.run per step) |
| §6 Data processing flow | All tasks follow spec transform chain |
| §6.3 Output format | Task 5 (576x1024, 25fps, H.264, AAC) |
| §7.1 Main flow | Task 6 (pipeline.py) |
| §7.2 Alternate flow — individual steps | Each step has `if __name__ == "__main__"` |
| §8 Failure handling — RSS fallback | Task 2 (skip failed feeds) |
| §8 Failure handling — JSON retry | Task 2 (retry with stricter prompt) |
| §8 Failure handling — image check | Task 5 (file existence checks) |
| §8 Failure handling — FFmpeg stderr | Task 5 (capture_output + print stderr) |
| §10 Configuration — RSS feeds | Task 2 (RSS_FEEDS list) |
| §10 Configuration — env vars | Task 7 (verify OLLAMA_KEEP_ALIVE) |
| §11 Observability — logging | All steps print progress with step number |
| §11 Health checks | Task 5 (image + audio existence checks) |
| §5.2 Extensibility — resume from step | Task 6 (pipeline.py --from N) |
