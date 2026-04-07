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
