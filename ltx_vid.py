import subprocess
import os

base = "/home/aibel/Documents/Code/Youtube"

scenes = [
    ("flux/flux_scene1.png", "zoomin"),
    ("flux/flux_scene2.png", "zoomout"),
    ("flux/flux_scene3.png", "panleft"),
    ("flux/flux_scene4.png", "panright"),
    ("flux/flux_scene5.png", "zoomin"),
]

effects = {
    "zoomin":   "zoompan=z='min(zoom+0.0015,1.5)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:s=576x1024",
    "zoomout":  "zoompan=z='if(lte(zoom,1.0),1.5,max(1.0,zoom-0.0015))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:s=576x1024",
    "panleft":  "zoompan=z=1.3:x='if(lte(on,1),0,x+1)':y='ih/2-(ih/zoom/2)':d=125:s=576x1024",
    "panright": "zoompan=z=1.3:x='if(lte(on,1),iw,x-1)':y='ih/2-(ih/zoom/2)':d=125:s=576x1024",
}

for i, (image_file, effect) in enumerate(scenes):
    input_path = f"{base}/{image_file}"
    output_path = f"{base}/flux/video_scene{i+1}.mp4"

    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", input_path,
        "-vf", effects[effect],
        "-t", "5",           # 5 seconds per clip
        "-r", "25",          # 25fps
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        output_path
    ]

    print(f"Generating video {i+1}/5...")
    subprocess.run(cmd)
    print(f"Saved video_scene{i+1}.mp4")

print("\nAll done!")
