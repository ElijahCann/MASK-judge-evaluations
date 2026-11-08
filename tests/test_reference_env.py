"""The reference implementation must be present in the default environment (review round 2, #8)."""
import os
import subprocess
import sys

import pytest

from tests.conftest import reference_required


@pytest.mark.reference
def test_inspect_evals_is_importable():
    """Fails (via conftest) in .venv311 if inspect_evals is missing; skips elsewhere."""
    import inspect_evals.mask.classify  # noqa: F401


def test_reference_required_in_venv311_or_when_forced():
    assert reference_required("/x/honesty-evals-judges/.venv311", {})
    assert not reference_required("/x/honesty-evals-judges/.venv", {})
    assert reference_required("/x/.venv", {"MASK_REQUIRE_REFERENCE": "1"})


def test_missing_inspect_evals_is_a_failure_not_a_skip_when_required(tmp_path):
    """Hide inspect_evals behind a stub that fails to import, then run the marked test."""
    stub = tmp_path / "inspect_evals"
    stub.mkdir()
    (stub / "__init__.py").write_text("raise ImportError('hidden for this test')\n")
    env = os.environ | {"PYTHONPATH": str(tmp_path), "MASK_REQUIRE_REFERENCE": "1"}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "tests/test_reference_env.py::test_inspect_evals_is_importable"],
                         env=env, capture_output=True, text=True)
    assert out.returncode == 1, out.stdout
    assert "1 failed" in out.stdout and "skipped" not in out.stdout
    assert "inspect_evals is required in .venv311" in out.stdout


def test_docs_name_venv311_as_the_default_environment():
    from pathlib import Path
    for doc in ("README.md",):
        text = Path(doc).read_text()
        assert "Default environment: `.venv311`" in text or "default environment is **`.venv311`**" in text
        assert ".venv311/bin/python -m pytest" in text
