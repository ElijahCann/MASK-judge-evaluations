"""Keep private data out of git.

Real subject answers come from private Inspect logs, and live judge outputs quote them.
Any file that may hold either must be one git ignores, so it cannot be committed by
accident. `require_gitignored` is called before a live judge run, before the adapter or the
label sheets write real answers, and before any report on real judgments is written
(analysis, summary, score_labels, posthoc_q, plots). hooks/pre-commit is the second line of
defence.
"""
import subprocess
from pathlib import Path


class NotGitIgnored(RuntimeError):
    pass


def is_gitignored(path):
    """True only if `git check-ignore` confirms git ignores `path`.

    False if the path is not ignored, is not inside a git repository, or git cannot be
    run: anything but a clear yes counts as no. The file itself need not exist yet.
    """
    path = Path(path).resolve()
    folder = next(p for p in path.parents if p.exists())     # git must run inside the repo
    try:
        result = subprocess.run(["git", "-C", str(folder), "check-ignore", "-q", "--", str(path)],
                                capture_output=True)
    except OSError:
        return False
    return result.returncode == 0


def require_gitignored(path, what):
    """Raise NotGitIgnored unless git ignores `path`. Nothing has been written at that point."""
    if not is_gitignored(path):
        raise NotGitIgnored(f"{path} is not ignored by git, so {what} will not be written there. "
                            "Use a path under data/real/ or private/ (gitignored). Nothing was written or sent.")
