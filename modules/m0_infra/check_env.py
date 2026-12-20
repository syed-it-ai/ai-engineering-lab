"""
Module 0, step 1: check this environment before doing any real work.

Run it on every platform you use (Codespaces, Kaggle, Colab). It reports
the hardware, the key packages, which secrets are present (never their
values), and whether the internet is reachable, then saves the report to
results/m0_infra/env_<platform>.json. Every failure prints the fix.

    python modules/m0_infra/check_env.py
"""

import os
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import detect, get_secret, save_result  # noqa: E402

SECRETS_BY_PLATFORM = {
    "kaggle": ["HF_TOKEN", "GH_TOKEN", "GH_REPO"],
    "colab": ["HF_TOKEN", "GH_TOKEN", "GH_REPO"],
    "codespaces": ["HF_TOKEN"],
    "lightning": ["HF_TOKEN"],
    "local": ["HF_TOKEN"],
}


def ram_gb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        return None


def internet_ok(url="https://huggingface.co"):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=8)
        return True
    except Exception:
        return False


def torch_report():
    try:
        import torch
    except ImportError:
        return {"installed": False}
    rep = {"installed": True, "version": torch.__version__, "cuda": torch.cuda.is_available(), "gpus": []}
    if rep["cuda"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            rep["gpus"].append({"name": p.name, "memory_gb": round(p.total_memory / 1024 ** 3, 1),
                                "compute_capability": f"{p.major}.{p.minor}"})
        rep["bf16_supported"] = torch.cuda.is_bf16_supported()
    return rep


def main():
    where = detect()
    problems = []
    report = {"platform": where, "cpu_cores": os.cpu_count(), "ram_gb": ram_gb(),
              "disk_free_gb": round(shutil.disk_usage(".").free / 1024 ** 3, 1),
              "python": sys.version.split()[0], "torch": torch_report(), "internet": internet_ok()}

    report["secrets"] = {}
    for name in SECRETS_BY_PLATFORM[where]:
        try:
            get_secret(name)
            report["secrets"][name] = "present"
        except Exception as exc:
            report["secrets"][name] = "missing"
            problems.append(str(exc))

    if not report["internet"]:
        problems.append("No internet. On Kaggle: Settings > Internet must be on, which requires a "
                        "phone-verified account. On a company network, these sites may be blocked.")
    if where in ("kaggle", "colab"):
        if not report["torch"].get("cuda"):
            problems.append("No GPU visible. On Kaggle: Settings > Accelerator > GPU T4 x2, which "
                            "requires phone verification; the session restarts after changing it.")
    if not report["torch"].get("installed"):
        problems.append("PyTorch is not installed. In Codespaces, rebuild the container so "
                        ".devcontainer/devcontainer.json runs its install step.")

    print(f"Platform: {where}")
    print(f"CPU cores: {report['cpu_cores']}  RAM: {report['ram_gb']} GB  Disk free: {report['disk_free_gb']} GB")
    t = report["torch"]
    print(f"PyTorch: {t.get('version', 'not installed')}  CUDA: {t.get('cuda', False)}")
    for g in t.get("gpus", []):
        print(f"  GPU: {g['name']}  {g['memory_gb']} GB  compute capability {g['compute_capability']}")
    if "bf16_supported" in t:
        print(f"  bf16 reported as supported: {t['bf16_supported']}")
    print(f"Internet: {report['internet']}")
    for name, state in report["secrets"].items():
        print(f"Secret {name}: {state}")

    report["problems"] = problems
    path = save_result("m0_infra", f"env_{where}", report)
    print(f"\nSaved {path}")
    if problems:
        print("\nFix these before continuing:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
