import os
from stable_diffusion_cpp import StableDiffusion

os.makedirs("flux", exist_ok=True)

sd = StableDiffusion(
    diffusion_model_path="/home/aibel/Documents/Code/Youtube/models/flux/flux1-schnell-Q4_K_S.gguf",
    t5xxl_path="/home/aibel/Documents/Code/Youtube/models/flux/t5-v1_1-xxl-encoder-Q4_K_M.gguf",
    vae_path="/home/aibel/Documents/Code/Youtube/models/flux/ae.safetensors",
    n_threads=16,
    verbose=True
)

prompts = [
    "RAW photo, ancient Jerusalem at golden hour, dome of the rock, cinematic god rays, photorealistic, masterpiece, best quality, ultra detailed, 8k, warm golden atmosphere, peaceful, holy land, sharp focus, professional photography",
    "RAW photo, ancient leather bound Bible open on wooden table, soft morning light streaming through window, dust particles in light rays, bokeh background, photorealistic, masterpiece, ultra detailed, 8k, peaceful, holy atmosphere",
    "RAW photo, sea of galilee at golden hour, calm water reflecting warm sunlight, fishing boats, distant mountains, cinematic, photorealistic, masterpiece, best quality, ultra detailed, 8k, peaceful, biblical landscape",
    "RAW photo, ancient olive trees in garden of gethsemane, golden hour light filtering through branches, Jerusalem in background, cinematic god rays, photorealistic, masterpiece, ultra detailed, 8k, peaceful, holy land",
    "RAW photo, wooden cross on hill at sunset, dramatic golden sky, warm light rays, silhouette, cinematic, photorealistic, masterpiece, best quality, ultra detailed, 8k, peaceful, powerful, spiritual atmosphere",
]

for i, prompt in enumerate(prompts):
    print(f"\nGenerating image {i+1}/5...")

    images = sd.generate_image(
        prompt=prompt,
        negative_prompt="cartoon, anime, blurry, ugly, watermark, low quality, deformed, text, logo, oversaturated",
        width=576,
        height=1024,
        sample_steps=8,
        cfg_scale=1.0,
        guidance=3.5,          # FLUX guidance scale
        sample_method="euler",
        scheduler="discrete",  # best scheduler for FLUX
        seed=42 + i,
        slg_scale=0.5,         # skip layer guidance - improves detail
        skip_layers=[7, 8, 9], # which layers to apply SLG to
        skip_layer_start=0.01,
        skip_layer_end=0.2,
        vae_tiling=False,      # keep off for 576x1024
        upscale_factor=1,
    )

    images[0].save(f"flux/flux_scene{i+1}.png")
    print(f"Saved flux/flux_scene{i+1}.png")

print("\nAll done!")