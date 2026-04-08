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
    for stale in glob.glob(os.path.join(AUDIO_DIR, "track*.wav")):
        os.remove(stale)

    # Verify all job files exist and are valid before loading model
    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        if not os.path.exists(job_file):
            print(f"Error: {job_file} not found. Run step1_gemma.py first.")
            sys.exit(1)
        with open(job_file) as f:
            job = json.load(f)
        if not job.get("music_prompt"):
            print(f"Error: {job_file} missing 'music_prompt' key.")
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
