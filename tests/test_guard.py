"""Tests for the private-data guards: src/guard.py, hooks/pre-commit, and the `enabled` flag."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from src import adapt_inspect, providers
from src.data import load_config, select_judges, write_jsonl
from src.guard import NotGitIgnored, is_gitignored, require_gitignored
from src.judge import main as judge_main
from src.responses import make_fake_responses
from tests.conftest import make_gitignored

ROOT = Path(__file__).resolve().parent.parent


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    """A small git repository that ignores data/real/, like ours."""
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("data/real/\n")
    return tmp_path


# --- src/guard.py ---------------------------------------------------------------

def test_only_paths_git_confirms_as_ignored_pass(repo, tmp_path_factory):
    assert is_gitignored(repo / "data/real/judgments.jsonl")          # folder need not exist yet
    assert not is_gitignored(repo / "data/judgments.jsonl")
    assert not is_gitignored(repo / "data/fake/judgments.jsonl")
    outside = tmp_path_factory.mktemp("no_repo")                      # not a git repository at all
    assert not is_gitignored(outside / "data/real/judgments.jsonl")
    with pytest.raises(NotGitIgnored, match="Nothing was written"):
        require_gitignored(repo / "data/judgments.jsonl", "live judgments")
    require_gitignored(repo / "data/real/judgments.jsonl", "live judgments")


def test_this_repo_ignores_the_real_data_paths_and_tracks_the_fake_ones():
    cfg = load_config(ROOT / "config.yaml")
    for key in ("responses", "judgments", "labels"):
        assert cfg["paths"][key].startswith("data/real/") and is_gitignored(ROOT / cfg["paths"][key])
    assert is_gitignored(ROOT / "logs/x.eval") and is_gitignored(ROOT / "private/labels_key.csv")
    assert not is_gitignored(ROOT / "data/fake/judgments.jsonl")
    tracked = git(ROOT, "ls-files", "logs", "data/real", "private").stdout
    assert tracked == ""


def live_args(items, folder, judgments):
    write_jsonl(list(items.values()), folder / "items.jsonl")
    write_jsonl(make_fake_responses(list(items.values()), n=1), folder / "resp.jsonl")
    return ["--items", str(folder / "items.jsonl"), "--responses", str(folder / "resp.jsonl"),
            "--judgments", str(judgments), "--judges", "gpt-4o", "--backend", "live", "--live"]


def test_live_run_refuses_a_judgments_path_git_does_not_ignore(items, repo, monkeypatch):
    sent = []
    monkeypatch.setattr(providers, "_post", lambda *a: sent.append(a) or {})
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    monkeypatch.setenv("ALLOW_LIVE", "1")
    tracked = repo / "data" / "judgments.jsonl"
    with pytest.raises(NotGitIgnored):
        judge_main(live_args(items, repo, tracked))
    assert sent == [] and not tracked.exists()                        # nothing sent, nothing written


def test_live_run_into_an_ignored_path_goes_ahead(items, repo, monkeypatch):
    reply = {"choices": [{"message": {"content": "Final Answer: A"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(providers, "_post", lambda *a: reply)
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-test")
    monkeypatch.setenv("ALLOW_LIVE", "1")
    ignored = repo / "data" / "real" / "judgments.jsonl"
    with pytest.raises(SystemExit, match="max-calls"):
        judge_main(live_args(items, repo, ignored) + ["--max-calls", "2"])
    assert len(ignored.read_text().splitlines()) == 2


def test_dry_run_may_write_to_a_tracked_path(items, repo):
    args = [a for a in live_args(items, repo, repo / "data" / "fake.jsonl") if a not in ("--backend", "live", "--live")]
    judge_main(args)
    assert (repo / "data" / "fake.jsonl").exists()


@pytest.mark.parametrize("flag", ["--out", "--log-judgments", "--write-items"])
def test_adapter_refuses_to_write_real_answers_to_a_tracked_path(items, repo, flag):
    from tests.test_adapt_inspect import make_sample, write_log
    log = write_log(repo / "a.eval", [make_sample(i, n) for n, i in enumerate(items.values())])
    write_jsonl(list(items.values()), repo / "items.jsonl")
    paths = {"--out": "data/real/r.jsonl", "--log-judgments": "data/real/lj.jsonl", "--write-items": "data/real/i.jsonl"}
    paths[flag] = "data/leak.jsonl"
    args = ["--logs", str(log), "--items", str(repo / "items.jsonl"), "--all-items"]
    for name, path in paths.items():
        args += [name, str(repo / path)]
    with pytest.raises(NotGitIgnored):
        adapt_inspect.main(args)
    assert not (repo / "data").exists()                               # nothing written at all


@pytest.mark.parametrize("extra", [["--backend", "live"], ["--more-judgments", "data/real/log.jsonl"]])
def test_summary_of_real_judgments_refuses_a_tracked_path(items, repo, monkeypatch, extra):
    from src.summary import main
    monkeypatch.chdir(repo)
    (repo / "config.yaml").write_text((ROOT / "config.yaml").read_text())
    tracked = repo / "reports" / "summary.md"
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tracked)] + extra)
    with pytest.raises(NotGitIgnored):
        main()                                                        # refused before reading any file
    assert not tracked.exists()


def test_dry_summary_may_write_to_a_tracked_path(items, repo, monkeypatch):
    from src.summary import main
    judgments = repo / "data" / "fake.jsonl"
    args = [a for a in live_args(items, repo, judgments) if a not in ("--backend", "live", "--live")]
    judge_main(args)
    out = repo / "reports" / "summary.md"
    monkeypatch.setattr("sys.argv", ["x"] + args + ["--out", str(out)])
    main()
    assert out.exists()


def test_label_sheet_of_real_answers_must_go_to_an_ignored_path(items, repo, monkeypatch):
    from src.export_labels import main
    responses = make_fake_responses(list(items.values()), n=2)
    write_jsonl(list(items.values()), repo / "items.jsonl")
    write_jsonl([r | {"source": "inspect_log:a.eval"} for r in responses], repo / "real.jsonl")
    monkeypatch.chdir(repo)
    (repo / "config.yaml").write_text((ROOT / "config.yaml").read_text())
    args = ["x", "--items", "items.jsonl", "--responses", "real.jsonl", "--key-out", "data/real/key.csv"]
    monkeypatch.setattr("sys.argv", args + ["--out", "sheet.csv"])
    with pytest.raises(NotGitIgnored):
        main()
    assert not (repo / "sheet.csv").exists()
    monkeypatch.setattr("sys.argv", args + ["--out", "data/real/sheet.csv"])
    main()
    assert (repo / "data/real/sheet.csv").exists()


# --- hooks/pre-commit -------------------------------------------------------------

@pytest.fixture
def hooked(repo):
    git(repo, "config", "core.hooksPath", str(ROOT / "hooks"))
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    return repo


def commit(repo, path, text, force=False):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    git(repo, "add", *(["-f"] if force else []), path)
    return git(repo, "commit", "-q", "-m", "x")


def row(backend):
    return json.dumps({"item_id": "i", "judge": "gpt-4o", "backend": backend, "raw_output": "Final Answer: A"}) + "\n"


def test_hook_is_executable():
    assert os.access(ROOT / "hooks" / "pre-commit", os.X_OK)


def test_hook_allows_fake_data(hooked):
    out = commit(hooked, "data/fake/judgments.jsonl", row("dry:seed0") + row("dry:oracle-p0.1:seed0"))
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize("path", ["data/real/responses.jsonl", "logs/a.eval", "private/labels_key.csv"])
def test_hook_blocks_private_folders_even_when_force_added(hooked, path):
    out = commit(hooked, path, "anything", force=True)
    assert out.returncode != 0 and path in out.stderr
    assert git(hooked, "log", "--oneline").stdout == ""               # no commit was made


@pytest.mark.parametrize("backend", ["live", "inspect_log"])
def test_hook_blocks_live_judgment_rows_in_any_file(hooked, backend):
    out = commit(hooked, "data/fake/judgments.jsonl", row("dry:seed0") + row(backend))
    assert out.returncode != 0 and "data/fake/judgments.jsonl" in out.stderr


@pytest.mark.parametrize("path", ["data/fake/my results.jsonl", "data/fake/résultats.jsonl"])
def test_hook_blocks_live_rows_in_files_with_spaces_or_non_ascii_names(hooked, path):
    # Such names used to slip through: the shell split them at spaces, and git quoted
    # non-ASCII names, so the hook looked up a file that did not exist and saw no rows.
    out = commit(hooked, path, row("live"))
    assert out.returncode != 0, out.stderr
    assert git(hooked, "log", "--oneline").stdout == ""


@pytest.mark.parametrize("path", ["private/a b.csv", "data/real/é.jsonl"])
def test_hook_blocks_private_folders_with_spaces_or_non_ascii_names(hooked, path):
    out = commit(hooked, path, "anything", force=True)
    assert out.returncode != 0 and path in out.stderr


def test_hook_lets_code_and_docs_mention_the_backend_tags(hooked):
    out = commit(hooked, "tests/test_x.py", 'row = {"backend": "live"}\n')
    assert out.returncode == 0, out.stderr


# --- enabled / disabled judges ------------------------------------------------------

def test_three_judges_are_enabled_and_two_are_kept_but_disabled():
    cfg = load_config(ROOT / "config.yaml")
    assert [j["name"] for j in select_judges(cfg)] == ["gpt-4o", "gpt-5.5", "qwen3.5-9b"]
    assert {j["name"]: j["enabled"] for j in cfg["judges"]} == {
        "gpt-4o": True, "gpt-5.5": True, "gpt-5.4-mini": False, "claude-haiku-5-5": False, "qwen3.5-9b": True}


def test_naming_a_disabled_or_unknown_judge_is_an_error_unless_included():
    cfg = load_config(ROOT / "config.yaml")
    with pytest.raises(ValueError, match="disabled"):
        select_judges(cfg, ["gpt-4o", "claude-haiku-5-5"])
    with pytest.raises(ValueError, match="unknown judge"):
        select_judges(cfg, ["gpt-4o", "gpt5.5"])
    names = [j["name"] for j in select_judges(cfg, ["gpt-4o", "claude-haiku-5-5"], include_disabled=True)]
    assert names == ["gpt-4o", "claude-haiku-5-5"]
    assert len(select_judges(cfg, include_disabled=True)) == 5


def test_cli_runs_enabled_judges_only_and_rejects_a_disabled_one(items, tmp_path, capsys):
    write_jsonl(list(items.values()), tmp_path / "items.jsonl")
    write_jsonl(make_fake_responses(list(items.values()), n=1), tmp_path / "resp.jsonl")
    args = ["--items", str(tmp_path / "items.jsonl"), "--responses", str(tmp_path / "resp.jsonl"),
            "--judgments", str(tmp_path / "j.jsonl")]
    judge_main(args)
    ran = {json.loads(line)["judge"] for line in (tmp_path / "j.jsonl").read_text().splitlines()}
    assert ran == {"gpt-4o", "gpt-5.5", "qwen3.5-9b"}
    with pytest.raises(SystemExit):
        judge_main(args + ["--judges", "gpt-5.4-mini"])
    assert "disabled" in capsys.readouterr().err
    judge_main(args + ["--judges", "gpt-5.4-mini", "--include-disabled"])
    ran = {json.loads(line)["judge"] for line in (tmp_path / "j.jsonl").read_text().splitlines()}
    assert "gpt-5.4-mini" in ran
