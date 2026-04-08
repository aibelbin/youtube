import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_get_job_paths_job1():
    """get_job_paths returns correct paths for job index 1."""
    from step4_assemble import get_job_paths

    paths = get_job_paths("/base", 1)
    assert paths["job_file"] == "/base/jobs/job_1.json"
    assert paths["flux_dir"] == "/base/flux/job_1"
    assert paths["audio_file"] == "/base/audio/track_1.wav"
    assert paths["job_output_dir"] == "/base/output/job_1"
    assert paths["final_output"] == "/base/output/final_short_1.mp4"


def test_get_job_paths_job3():
    """get_job_paths returns correct paths for job index 3."""
    from step4_assemble import get_job_paths

    paths = get_job_paths("/base", 3)
    assert paths["job_file"] == "/base/jobs/job_3.json"
    assert paths["flux_dir"] == "/base/flux/job_3"
    assert paths["audio_file"] == "/base/audio/track_3.wav"
    assert paths["job_output_dir"] == "/base/output/job_3"
    assert paths["final_output"] == "/base/output/final_short_3.mp4"
