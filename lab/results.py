"""
Every experiment saves its result as a JSON file under results/<module>/.

Notebook sessions get wiped, so results are files committed to git, not
something you remember. Each file also records where and how it ran
(platform, Python, package versions, GPU, git commit), because a number
with no record of its setup cannot be reproduced or trusted later.
"""

import datetime as dt
import importlib
import json
import platform
import subprocess
from pathlib import Path

from .env import REPO_ROOT, detect

_TRACKED_PACKAGES = ("torch", "transformers", "huggingface_hub", "numpy")


def _package_versions():
    versions = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception:
            versions[name] = None
    return versions


def _git_commit(root):
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _gpu_names():
    try:
        import torch
        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return []


def environment_snapshot(root=REPO_ROOT):
    return {
        "platform": detect(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "packages": _package_versions(),
        "gpus": _gpu_names(),
        "git_commit": _git_commit(root),
    }


def save_result(module, name, data, root=REPO_ROOT):
    """Write results/<module>/<name>.json and return its path."""
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Result name must be letters, digits, - or _: {name!r}")
    out_dir = Path(root) / "results" / module
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    record = {"module": module, "name": name, "environment": environment_snapshot(root), "data": data}
    path.write_text(json.dumps(record, indent=2, default=str))
    return path
