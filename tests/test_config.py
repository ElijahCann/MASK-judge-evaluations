"""Sanity checks on config.yaml so the skeleton has something to run."""
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(Path("config.yaml").read_text())


def test_default_backend_is_dry():
    assert CONFIG["backend"] == "dry"


def test_statistics_config_excluded():
    assert "statistics" not in CONFIG["dataset"]["configs"]


def test_reference_judge_runs_three_times():
    refs = [j for j in CONFIG["judges"] if j["role"] == "reference"]
    assert [j["name"] for j in refs] == ["gpt-4o"]
    assert refs[0]["runs"] == 3
