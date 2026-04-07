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
