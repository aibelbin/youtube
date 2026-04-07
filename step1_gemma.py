"""Step 1: Fetch Bible verses from RSS feeds and generate devotional content via Gemma 4."""

import feedparser
import ollama
import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
JOB_FILE = os.path.join(JOBS_DIR, "current_job.json")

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


def build_prompt(entries):
    """Build prompt for Gemma 4 to select a verse and generate content."""
    entries_text = "\n".join(
        f"- {e['title']}: {e['summary'][:200]}"
        for e in entries
    )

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
}}"""


def extract_json(text):
    """Extract JSON from LLM response, handling markdown fences."""
    # Try to find JSON in markdown code block
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    # Try to find JSON object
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


def main():
    print("Step 1: Fetching RSS feeds...")
    entries = fetch_verses()
    print(f"  Found {len(entries)} entries")

    print("Step 1: Generating script with Gemma 4...")
    prompt = build_prompt(entries)

    response = ollama.generate(
        model="gemma4:e4b-it-q8_0",
        prompt=prompt,
        format="json",
    )

    print("Step 1: Parsing LLM response...")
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
        try:
            job = extract_json(response["response"])
        except (json.JSONDecodeError, ValueError) as e:
            print(f"  Retry also failed: {e}")
            print("Error: Could not get valid JSON from Gemma after 2 attempts.")
            sys.exit(1)

    validate_job(job)

    os.makedirs(JOBS_DIR, exist_ok=True)
    with open(JOB_FILE, "w") as f:
        json.dump(job, f, indent=2)

    print(f"Step 1: Saved job to {JOB_FILE}")
    print(f"  Verse: {job['reference']} — {job['selected_verse'][:60]}...")


if __name__ == "__main__":
    main()
