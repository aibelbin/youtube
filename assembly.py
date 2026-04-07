import subprocess
import os

base = "/home/aibel/Documents/Code/Youtube"
flux = f"{base}/flux"
audio = f"{base}/audio"
output = f"{base}/output"

os.makedirs(output, exist_ok=True)

# Your 5 images
images = [
    f"{flux}/flux_scene1.png",
    f"{flux}/flux_scene2.png",
    f"{flux}/flux_scene3.png",
    f"{flux}/flux_scene4.png",
    f"{flux}/flux_scene5.png",
]

# Ken Burns effects per scene
effects = [
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='if(lte(zoom,1.0),1.3,zoom-0.0008)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)+(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)-(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
]

# Captions per scene
captions = [
    "For God so loved the world",
    "that he gave his only Son",
    "— John 3:16",
    "His love knows no bounds",
    "Trust in Him today",
]

# Step 1 — generate individual clips with captions
clips = []
for i, (image, effect, caption) in enumerate(zip(images, effects, captions)):
    clip_path = f"{output}/clip_{i+1}.mp4"
    clips.append(clip_path)

    # escape single quotes in caption
    safe_caption = caption.replace("'", "\\'")

    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", image,
        "-vf", (
            f"{effect},"
            f"drawtext=text='{safe_caption}':"
            f"fontcolor=white:"
            f"fontsize=40:"
            f"borderw=3:"
            f"bordercolor=black:"
            f"x=(w-text_w)/2:"
            f"y=h-150:"
            f"alpha='if(lt(t,0.5),t/0.5,if(gt(t,4.5),(5-t)/0.5,1))'"  # fade in/out
        ),
        "-t", "5",
        "-r", "25",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        clip_path
    ]

    print(f"Generating clip {i+1}/5...")
    subprocess.run(cmd, check=True)

# Step 2 — write concat file
concat_file = f"{output}/concat.txt"
with open(concat_file, "w") as f:
    for clip in clips:
        f.write(f"file '{clip}'\n")

# Step 3 — concatenate all clips
joined = f"{output}/joined.mp4"
subprocess.run([
    "ffmpeg", "-y",
    "-f", "concat",
    "-safe", "0",
    "-i", concat_file,
    "-c", "copy",
    joined
], check=True)

# Step 4 — add music
final = f"{output}/final_short.mp4"
subprocess.run([
    "ffmpeg", "-y",
    "-i", joined,
    "-i", f"{audio}/track_1.wav",
    "-filter_complex",
    "[1:a]volume=0.3,afade=t=in:d=2,afade=t=out:st=23:d=2[music]",
    "-map", "0:v",
    "-map", "[music]",
    "-c:v", "copy",
    "-c:a", "aac",
    "-b:a", "192k",
    "-shortest",
    final
], check=True)

print(f"\nDone! Final video saved to {final}")
