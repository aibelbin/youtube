import pytest
import json


class TestExtractJson:
    """Test JSON extraction from LLM output."""

    def test_extracts_plain_json(self):
        from step1_gemma import extract_json

        text = '{"selected_verse": "Test verse", "reference": "John 3:16"}'
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"
        assert result["reference"] == "John 3:16"

    def test_extracts_json_from_markdown_fence(self):
        from step1_gemma import extract_json

        text = """Here is the JSON:
```json
{"selected_verse": "Test verse", "reference": "John 3:16"}
```
"""
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"

    def test_extracts_json_from_fence_without_language(self):
        from step1_gemma import extract_json

        text = """```
{"selected_verse": "Test verse", "reference": "John 3:16"}
```"""
        result = extract_json(text)
        assert result["selected_verse"] == "Test verse"

    def test_extracts_json_with_surrounding_text(self):
        from step1_gemma import extract_json

        text = """Sure! Here's the devotional content:
{"selected_verse": "Be still", "reference": "Psalm 46:10"}
I hope this helps!"""
        result = extract_json(text)
        assert result["selected_verse"] == "Be still"

    def test_raises_on_no_json(self):
        from step1_gemma import extract_json

        with pytest.raises(ValueError, match="No valid JSON"):
            extract_json("This has no JSON at all")

    def test_raises_on_invalid_json(self):
        from step1_gemma import extract_json

        with pytest.raises((ValueError, json.JSONDecodeError)):
            extract_json("{invalid json here}")


class TestValidateJob:
    """Test job JSON validation."""

    def _valid_job(self):
        return {
            "selected_verse": "For God so loved the world",
            "reference": "John 3:16",
            "script": "A 30 second devotional reflection.",
            "captions": ["Cap 1", "Cap 2", "Cap 3", "Cap 4", "Cap 5"],
            "image_prompts": ["Prompt 1", "Prompt 2", "Prompt 3", "Prompt 4", "Prompt 5"],
            "music_prompt": "calm orchestral music",
        }

    def test_valid_job_passes(self):
        from step1_gemma import validate_job

        validate_job(self._valid_job())  # should not raise

    def test_missing_field_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        del job["reference"]
        with pytest.raises(ValueError, match="Missing required field: reference"):
            validate_job(job)

    def test_captions_not_list_raises(self):
        from step1_gemma import validate_job
        job = self._valid_job()
        job["captions"] = "not a list"
        with pytest.raises(ValueError, match="must be a list"):
            validate_job(job)

    def test_image_prompts_not_list_raises(self):
        from step1_gemma import validate_job
        job = self._valid_job()
        job["image_prompts"] = "not a list"
        with pytest.raises(ValueError, match="must be a list"):
            validate_job(job)

    def test_wrong_caption_count_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        job["captions"] = ["Only one"]
        with pytest.raises(ValueError, match="Expected 5 captions"):
            validate_job(job)

    def test_wrong_image_prompt_count_raises(self):
        from step1_gemma import validate_job

        job = self._valid_job()
        job["image_prompts"] = ["One", "Two", "Three"]
        with pytest.raises(ValueError, match="Expected 5 image prompts"):
            validate_job(job)


class TestBuildPrompt:
    """Test prompt construction."""

    def test_includes_entry_titles(self):
        from step1_gemma import build_prompt

        entries = [
            {"title": "Daily Bread: Psalm 23", "summary": "The Lord is my shepherd.", "link": "http://example.com"},
            {"title": "John 3:16 Reflection", "summary": "For God so loved the world.", "link": "http://example.com"},
        ]
        prompt = build_prompt(entries)
        assert "Daily Bread: Psalm 23" in prompt
        assert "John 3:16 Reflection" in prompt
        assert "selected_verse" in prompt  # JSON template is in prompt


def test_build_prompt_no_exclusions():
    """build_prompt with empty used_references has no exclusion line."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=[])
    assert "Do NOT select" not in prompt


def test_build_prompt_with_exclusions():
    """build_prompt includes exclusion instruction when references are provided."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=["John 3:16", "Psalm 23:1"])
    assert "Do NOT select" in prompt
    assert "John 3:16" in prompt
    assert "Psalm 23:1" in prompt


def test_build_prompt_exclusions_at_end():
    """Exclusion instruction appears after the JSON template."""
    from step1_gemma import build_prompt

    entries = [{"title": "Test", "summary": "Summary text", "link": "http://example.com"}]
    prompt = build_prompt(entries, used_references=["Romans 8:28"])
    assert prompt.index("Do NOT select") > prompt.index("music_prompt")
