import glob
import json
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_infer_count_from_job_files():
    """infer_count_from_jobs returns number of job_N.json files found."""
    from pipeline import infer_count_from_jobs

    with tempfile.TemporaryDirectory() as tmpdir:
        jobs_dir = os.path.join(tmpdir, "jobs")
        os.makedirs(jobs_dir)
        for i in range(1, 4):
            open(os.path.join(jobs_dir, f"job_{i}.json"), "w").close()

        assert infer_count_from_jobs(tmpdir) == 3


def test_infer_count_returns_1_when_no_jobs():
    """infer_count_from_jobs returns 1 when no job files exist."""
    from pipeline import infer_count_from_jobs

    with tempfile.TemporaryDirectory() as tmpdir:
        assert infer_count_from_jobs(tmpdir) == 1
