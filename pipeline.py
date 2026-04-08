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
import re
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
    found = [
        f for f in glob.glob(pattern)
        if re.match(r"job_\d+\.json$", os.path.basename(f))
    ]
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
