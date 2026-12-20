"""
Get the repo into a notebook session, and get results back into GitHub.

A Kaggle or Colab session has no git login. The token from your secrets
is used only for the single clone or push command that needs it: it is
never written into .git/config, and every line of git output passes
through redact() first, so a failed push cannot print your token.
"""

import subprocess
from pathlib import Path

from .env import redact


def authed_url(repo, token):
    owner = repo.split("/")[0]
    return f"https://{owner}:{token}@github.com/{repo}.git"


def public_url(repo):
    return f"https://github.com/{repo}.git"


def _run(cmd, cwd=None, token=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    output = redact(proc.stdout + proc.stderr, token)
    if proc.returncode != 0:
        shown = redact(" ".join(cmd), token)
        raise RuntimeError(f"Command failed ({proc.returncode}): {shown}\n{output}")
    return output


def clone(repo, dest, token, branch="main"):
    dest = Path(dest)
    if (dest / ".git").exists():
        _run(["git", "pull", authed_url(repo, token), branch], cwd=dest, token=token)
    else:
        _run(["git", "clone", "--branch", branch, authed_url(repo, token), str(dest)], token=token)
    # Scrub the token from the saved remote immediately.
    _run(["git", "remote", "set-url", "origin", public_url(repo)], cwd=dest, token=token)
    return dest


def commit_and_push(repo_dir, paths, message, repo, token, branch="main"):
    """Commit the given paths, then push. Returns whether a new commit was made.

    The push always runs, even with nothing new to commit, so a commit left
    behind by an earlier failed push (for example a token without write
    permission) is sent on the next run instead of silently staying local.
    """
    repo_dir = Path(repo_dir)
    _run(["git", "config", "user.name", "ai-lab-notebook"], cwd=repo_dir)
    _run(["git", "config", "user.email", "ai-lab-notebook@users.noreply.github.com"], cwd=repo_dir)
    _run(["git", "add", *[str(p) for p in paths]], cwd=repo_dir)
    committed = bool(_run(["git", "status", "--porcelain"], cwd=repo_dir).strip())
    if committed:
        _run(["git", "commit", "-m", message], cwd=repo_dir)
    _run(["git", "pull", "--rebase", authed_url(repo, token), branch], cwd=repo_dir, token=token)
    _run(["git", "push", authed_url(repo, token), f"HEAD:{branch}"], cwd=repo_dir, token=token)
    return committed
