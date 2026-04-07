"""Step 4: Assemble final YouTube Short — Ken Burns + captions + background music via FFmpeg."""

import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOB_FILE = os.path.join(BASE_DIR, "jobs", "current_job.json")
FLUX_DIR = os.path.join(BASE_DIR, "flux")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Ken Burns effects — alternating zoom/pan for visual variety
EFFECTS = [
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='if(lte(zoom,1.0),1.3,zoom-0.0008)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)+(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)-(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
]


def main():
    print("Step 4: Loading job file...")
    if not os.path.exists(JOB_FILE):
        print(f"Error: {JOB_FILE} not found. Run step1_gemma.py first.")
        sys.exit(1)

    with open(JOB_FILE) as f:
        job = json.load(f)

    captions = job["captions"]
    if len(captions) != 5:
        print(f"Error: Expected 5 captions, got {len(captions)}")
        sys.exit(1)

    # Verify all 5 images exist
    for i in range(1, 6):
        img = os.path.join(FLUX_DIR, f"flux_scene{i}.png")
        if not os.path.exists(img):
            print(f"Error: Missing image {img}")
            sys.exit(1)

    # Verify audio exists
    audio_file = os.path.join(AUDIO_DIR, "track.wav")
    if not os.path.exists(audio_file):
        print(f"Error: Missing audio {audio_file}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Phase 1: Generate individual clips with Ken Burns + captions
    clips = []
    for i in range(5):
        image = os.path.join(FLUX_DIR, f"flux_scene{i + 1}.png")
        clip_path = os.path.join(OUTPUT_DIR, f"clip_{i + 1}.mp4")
        clips.append(clip_path)

        safe_caption = captions[i].replace("'", "\\'")

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", image,
            "-vf", (
                f"{EFFECTS[i]},"
                f"drawtext=text='{safe_caption}':"
                f"fontcolor=white:"
                f"fontsize=40:"
                f"borderw=3:"
                f"bordercolor=black:"
                f"x=(w-text_w)/2:"
                f"y=h-150:"
                f"alpha='if(lt(t,0.5),t/0.5,if(gt(t,4.5),(5-t)/0.5,1))'"
            ),
            "-t", "5",
            "-r", "25",
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "slow",
            "-pix_fmt", "yuv420p",
            clip_path,
        ]

        print(f"Step 4: Generating clip {i + 1}/5...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error: FFmpeg failed for clip {i + 1}")
            print(result.stderr)
            sys.exit(1)

    # Phase 2: Write concat demuxer file
    concat_file = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_file, "w") as f:
        for clip in clips:
            f.write(f"file '{clip}'\n")

    # Phase 3: Concatenate all clips
    joined = os.path.join(OUTPUT_DIR, "joined.mp4")
    print("Step 4: Concatenating clips...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_file,
        "-c", "copy",
        joined,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: FFmpeg concat failed")
        print(result.stderr)
        sys.exit(1)

    # Phase 4: Mix background music at 30% volume with fade in/out
    final = os.path.join(OUTPUT_DIR, "final_short.mp4")
    print("Step 4: Mixing background music...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", joined,
        "-i", audio_file,
        "-filter_complex",
        "[1:a]volume=0.3,afade=t=in:d=2,afade=t=out:st=23:d=2[music]",
        "-map", "0:v",
        "-map", "[music]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        final,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: FFmpeg audio mix failed")
        print(result.stderr)
        sys.exit(1)

    print(f"\nStep 4: Done! Final video: {final}")


if __name__ == "__main__":
    main()
