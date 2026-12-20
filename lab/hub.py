"""
Save trained models and checkpoints to your personal Hugging Face account.

Kaggle and Colab delete everything when a session ends, so any model worth
keeping must leave the session before it closes. Repos are private by
default; making something public is always a deliberate choice.
"""

import re

from .env import get_secret, redact

_REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def validate_repo_name(name):
    if not _REPO_NAME.match(name):
        raise ValueError(f"Invalid Hugging Face repo name {name!r}: use letters, digits, '.', '_' or '-'.")
    return name


def push_folder(local_dir, repo_name, repo_type="model", private=True, token=None):
    """Upload a folder to <your-username>/<repo_name> and return its URL."""
    from huggingface_hub import HfApi

    validate_repo_name(repo_name)
    token = token or get_secret("HF_TOKEN")
    try:
        api = HfApi(token=token)
        user = api.whoami()["name"]
        repo_id = f"{user}/{repo_name}"
        api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
        api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type=repo_type)
    except Exception as exc:
        raise RuntimeError(redact(f"Hugging Face upload failed: {exc}", token)) from None
    prefix = "" if repo_type == "model" else f"{repo_type}s/"
    return f"https://huggingface.co/{prefix}{repo_id}"
