"""Step 1: Fetch Bible verses from RSS feeds and generate devotional content via Gemma 4."""

import argparse
import feedparser
import glob
import json
import ollama
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")

RSS_FEEDS = [
    "https://www.biblegateway.com/votd/get/?format=atom&version=NIV",
    "https://odb.org/feed/",
    "https://www.desiringgod.org/blog.rss",
]


def fetch_verses():
    """Fetch entries from all RSS feeds."""
    entries = []
    for url in RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:
                entries.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "link": entry.get("link", ""),
                })
        except Exception as e:
            print(f"  Warning: Failed to fetch {url}: {e}")

    if not entries:
        print("Error: All RSS feeds failed")
        sys.exit(1)

    return entries


def build_prompt(entries, used_references=None):
    """Build prompt for Gemma 4 to select a verse and generate content."""
    entries_text = "\n".join(
        f"- {e['title']}: {e['summary'][:200]}"
        for e in entries
    )

    exclusion = ""
    if used_references:
        refs = ", ".join(used_references)
        exclusion = f"\n\nDo NOT select any of these already-used references: {refs}. Choose a completely different verse."

    return f"""You are a devotional content creator for YouTube Shorts. Below are today's Bible-related articles and devotionals.

ARTICLES:
{entries_text}

YOUR TASK:
1. Select the most inspiring verse or passage from the articles above
2. Generate a 30-second devotional script (5 sentences)
3. Create 5 short captions (one per scene, max 8 words each)
4. Create 5 detailed image prompts for photorealistic biblical scenes
5. Create a music prompt for calm devotional background music

Each image prompt MUST start with "RAW photo," and include: the scene description, "cinematic, photorealistic, masterpiece, best quality, ultra detailed, 8k" quality tags, and mood/lighting descriptors.

RESPOND WITH ONLY THIS JSON (no other text):
{{
  "selected_verse": "the exact verse text",
  "reference": "Book Chapter:Verse",
  "script": "30 second devotional reflection in 5 sentences",
  "captions": [
    "caption for scene 1 (max 8 words)",
    "caption for scene 2 (max 8 words)",
    "caption for scene 3 (max 8 words)",
    "caption for scene 4 (max 8 words)",
    "caption for scene 5 (max 8 words)"
  ],
  "image_prompts": [
    "RAW photo, [detailed scene 1], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 2], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 3], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 4], cinematic, photorealistic, masterpiece, 8k",
    "RAW photo, [detailed scene 5], cinematic, photorealistic, masterpiece, 8k"
  ],
  "music_prompt": "calm orchestral music, peaceful devotional, soft strings, cinematic"
}}{exclusion}"""


def extract_json(text):
    """Extract JSON from LLM response, handling markdown fences."""
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("No valid JSON found in LLM response")


def validate_job(job):
    """Validate the job JSON has all required fields with correct structure."""
    required = ["selected_verse", "reference", "script", "captions", "image_prompts", "music_prompt"]
    for field in required:
        if field not in job:
            raise ValueError(f"Missing required field: {field}")

    if not isinstance(job["captions"], list):
        raise ValueError("captions must be a list")
    if not isinstance(job["image_prompts"], list):
        raise ValueError("image_prompts must be a list")

    if len(job["captions"]) != 5:
        raise ValueError(f"Expected 5 captions, got {len(job['captions'])}")

    if len(job["image_prompts"]) != 5:
        raise ValueError(f"Expected 5 image prompts, got {len(job['image_prompts'])}")


def generate_job(entries, used_references):
    """Call Gemma and return a validated job dict. Retries once on JSON parse failure."""
    prompt = build_prompt(entries, used_references)

    response = ollama.generate(
        model="gemma4:e4b-it-q8_0",
        prompt=prompt,
        format="json",
    )

    try:
        job = extract_json(response["response"])
    except (json.JSONDecodeError, ValueError) as e:
        print(f"  First attempt failed: {e}")
        print("  Retrying with stricter prompt...")
        retry_prompt = (
            prompt
            + "\n\nCRITICAL: Respond with ONLY the JSON object. "
            "No markdown fences, no explanation, no text before or after. Just the raw JSON."
        )
        response = ollama.generate(
            model="gemma4:e4b-it-q8_0",
            prompt=retry_prompt,
            format="json",
        )
        job = extract_json(response["response"])

    validate_job(job)
    return job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1, help="Number of job files to generate")
    args = parser.parse_args()

    # Clean stale job files from previous runs
    os.makedirs(JOBS_DIR, exist_ok=True)
    for stale in glob.glob(os.path.join(JOBS_DIR, "job_*.json")):
        os.remove(stale)

    print("Step 1: Fetching RSS feeds...")
    entries = fetch_verses()
    print(f"  Found {len(entries)} entries")

    used_references = []
    for i in range(1, args.count + 1):
        print(f"\nStep 1: Generating script {i}/{args.count} with Gemma 4...")
        try:
            job = generate_job(entries, used_references)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error: Could not get valid JSON from Gemma after 2 attempts for job {i}: {e}")
            sys.exit(1)

        used_references.append(job["reference"])

        job_file = os.path.join(JOBS_DIR, f"job_{i}.json")
        with open(job_file, "w") as f:
            json.dump(job, f, indent=2)

        print(f"  Saved {job_file}")
        print(f"  Verse: {job['reference']} — {job['selected_verse'][:60]}...")

    print(f"\nStep 1: Done. Generated {args.count} job file(s).")


if __name__ == "__main__":
    main()
