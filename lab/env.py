"""
Where is this code running, and how do I get a secret here?

Every platform stores secrets differently: Kaggle has a secrets panel,
Colab has a key icon, Codespaces injects environment variables, and a
local machine uses a .env file. get_secret() hides all of that, so
module code calls one function and works everywhere.

Secret values are never printed. redact() strips them from any text
before it is shown, because one leaked token in a log or a traceback
is enough to compromise an account.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_HINTS = {
    "kaggle": "In the notebook: Add-ons > Secrets > add {name}, then tick it for THIS notebook. "
              "Secrets are attached per notebook; an unticked secret is invisible.",
    "colab": "Click the key icon in the left sidebar, add {name}, and switch on notebook access.",
    "codespaces": "github.com/settings/codespaces > New secret > {name}, give it access to this "
                  "repository, then restart the codespace so it is injected.",
    "lightning": "Add {name}=... to the .env file in the repository root (it is git-ignored).",
    "local": "Add {name}=... to the .env file in the repository root (it is git-ignored).",
}


class MissingSecret(RuntimeError):
    pass


def detect():
    """Return which platform this code is running on."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if os.environ.get("CODESPACES") == "true":
        return "codespaces"
    if any(k.startswith("LIGHTNING_") for k in os.environ):
        return "lightning"
    return "local"


def _from_dotenv(name, root=REPO_ROOT):
    env_file = Path(root) / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip().strip('"').strip("'") or None
    return None


def get_secret(name, required=True):
    """Fetch a secret from whichever store this platform uses."""
    where = detect()
    value = None
    if where == "kaggle":
        try:
            from kaggle_secrets import UserSecretsClient
            value = UserSecretsClient().get_secret(name)
        except Exception:
            value = None
    elif where == "colab":
        try:
            from google.colab import userdata
            value = userdata.get(name)
        except Exception:
            value = None
    if not value:
        value = os.environ.get(name) or None
    if not value:
        value = _from_dotenv(name)
    if not value and required:
        raise MissingSecret(f"Secret {name} not found on {where}. " + _HINTS[where].format(name=name))
    return value


def redact(text, *secrets):
    """Replace every secret value in text with [REDACTED]."""
    text = str(text)
    for s in secrets:
        if s:
            text = text.replace(s, "[REDACTED]")
    return text
