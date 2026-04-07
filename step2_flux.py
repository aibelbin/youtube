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
