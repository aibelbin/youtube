import torch
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

torch.set_num_threads(16)

model = MusicGen.get_pretrained("facebook/musicgen-small")
model.set_generation_params(
    duration=30,        # 30 seconds
    temperature=1.0,
    top_k=250,
    top_p=0.0,
    cfg_coef=3.0        # how closely it follows the prompt
)

prompts = [
    "calm orchestral music, peaceful devotional, soft strings, cinematic, inspiring, no drums",
    "gentle piano with soft strings, peaceful worship music, cinematic, calm, inspiring",
    "ambient orchestral, biblical epic, soft choir, cinematic peace, gentle strings",
]

for i, prompt in enumerate(prompts):
    print(f"Generating track {i+1}/3...")
    wav = model.generate([prompt])
    audio_write(
        f"/home/aibel/Documents/Code/Youtube/audio/track_{i+1}",
        wav[0].cpu(),
        model.sample_rate,
        strategy="loudness"
    )
    print(f"Saved track_{i+1}.wav")

print("All done!")
