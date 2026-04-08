"""Step 4: Assemble final YouTube Shorts — Ken Burns + captions + background music via FFmpeg."""

import argparse
import json
import os
import shutil
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Ken Burns effects — alternating zoom/pan for visual variety
EFFECTS = [
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='if(lte(zoom,1.0),1.3,zoom-0.0008)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)+(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z=1.2:x='iw/2-(iw/zoom/2)-(iw/zoom/2)*on/125':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
    "zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=125:fps=25:s=576x1024",
]


def get_job_paths(base_dir, job_idx):
    """Return all file paths for a given job index."""
    return {
        "job_file": os.path.join(base_dir, "jobs", f"job_{job_idx}.json"),
        "flux_dir": os.path.join(base_dir, "flux", f"job_{job_idx}"),
        "audio_file": os.path.join(base_dir, "audio", f"track_{job_idx}.wav"),
        "job_output_dir": os.path.join(base_dir, "output", f"job_{job_idx}"),
        "final_output": os.path.join(base_dir, "output", f"final_short_{job_idx}.mp4"),
    }


def assemble_video(job_idx):
    """Assemble one final video for the given job index."""
    paths = get_job_paths(BASE_DIR, job_idx)

    print(f"\nStep 4: Assembling video {job_idx}...")

    if not os.path.exists(paths["job_file"]):
        print(f"Error: Missing job file {paths['job_file']}")
        sys.exit(1)

    with open(paths["job_file"]) as f:
        job = json.load(f)

    captions = job["captions"]
    if len(captions) != 5:
        print(f"Error: Expected 5 captions, got {len(captions)}")
        sys.exit(1)

    for i in range(1, 6):
        img = os.path.join(paths["flux_dir"], f"scene_{i}.png")
        if not os.path.exists(img):
            print(f"Error: Missing image {img}")
            sys.exit(1)

    if not os.path.exists(paths["audio_file"]):
        print(f"Error: Missing audio {paths['audio_file']}")
        sys.exit(1)

    os.makedirs(paths["job_output_dir"], exist_ok=True)

    # Phase 1: Generate individual clips with Ken Burns + captions
    clips = []
    for i in range(5):
        image = os.path.join(paths["flux_dir"], f"scene_{i + 1}.png")
        clip_path = os.path.join(paths["job_output_dir"], f"clip_{i + 1}.mp4")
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

        print(f"  Generating clip {i + 1}/5...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Error: FFmpeg failed for clip {i + 1}")
            print(result.stderr)
            sys.exit(1)

    # Phase 2: Concat demuxer file
    concat_file = os.path.join(paths["job_output_dir"], "concat.txt")
    with open(concat_file, "w") as f:
        for clip in clips:
            f.write(f"file '{clip}'\n")

    # Phase 3: Concatenate clips
    joined = os.path.join(paths["job_output_dir"], "joined.mp4")
    print("  Concatenating clips...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", concat_file,
        "-c", "copy",
        joined,
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print("Error: FFmpeg concat failed")
        print(result.stderr)
        sys.exit(1)

    # Phase 4: Mix background music at 30% volume with fade in/out
    print("  Mixing background music...")
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", joined,
        "-i", paths["audio_file"],
        "-filter_complex",
        "[1:a]volume=0.3,afade=t=in:d=2,afade=t=out:st=23:d=2[music]",
        "-map", "0:v",
        "-map", "[music]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        paths["final_output"],
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print("Error: FFmpeg audio mix failed")
        print(result.stderr)
        sys.exit(1)

    print(f"  Done: {paths['final_output']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()

    # Clean stale output dirs and final videos
    if os.path.exists(OUTPUT_DIR):
        for stale in os.listdir(OUTPUT_DIR):
            stale_path = os.path.join(OUTPUT_DIR, stale)
            if os.path.isdir(stale_path) and stale.startswith("job_"):
                shutil.rmtree(stale_path)
            elif stale.startswith("final_short_") and stale.endswith(".mp4"):
                os.remove(stale_path)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i in range(1, args.count + 1):
        assemble_video(i)

    print(f"\nStep 4: Done. Assembled {args.count} video(s).")
    for i in range(1, args.count + 1):
        paths = get_job_paths(BASE_DIR, i)
        print(f"  Video {i}: {paths['final_output']}")


if __name__ == "__main__":
    main()
