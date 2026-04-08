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
    if os.path.exists(FLUX_DIR):
        for stale in os.listdir(FLUX_DIR):
            stale_path = os.path.join(FLUX_DIR, stale)
            if os.path.isdir(stale_path) and stale.startswith("job_"):
                shutil.rmtree(stale_path)

    # Verify all job files exist and are valid before loading the model
    for i in range(1, args.count + 1):
        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        if not os.path.exists(job_file):
            print(f"Error: {job_file} not found. Run step1_gemma.py first.")
            sys.exit(1)
        with open(job_file) as f:
            job = json.load(f)
        prompts = job.get("image_prompts", [])
        if len(prompts) != 5:
            print(f"Error: {job_file} has {len(prompts)} image_prompts, expected 5.")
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
