"""
Offline tests: no GPU, network or real tokens needed. Run with:

    python -m unittest discover tests -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "modules" / "m0_infra"))

from lab import env, gitsync, hub, results  # noqa: E402
import matmul_experiment as mx  # noqa: E402
import check_env  # noqa: E402

FAKE_TOKEN = "github_pat_FAKE0000000000000000000000"
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if k not in ("KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG", "CODESPACES", "HF_TOKEN", "GH_TOKEN", "GH_REPO") and not k.startswith("LIGHTNING_")}


class TestEnv(unittest.TestCase):
    def test_detects_each_platform(self):
        cases = [({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "kaggle"), ({"COLAB_RELEASE_TAG": "x"}, "colab"),
                 ({"CODESPACES": "true"}, "codespaces"), ({"LIGHTNING_CLOUD_PROJECT_ID": "x"}, "lightning"), ({}, "local")]
        for extra, expected in cases:
            with mock.patch.dict(os.environ, {**CLEAN_ENV, **extra}, clear=True):
                self.assertEqual(env.detect(), expected)

    def test_secret_from_environment_variable(self):
        with mock.patch.dict(os.environ, {**CLEAN_ENV, "CODESPACES": "true", "HF_TOKEN": "abc"}, clear=True):
            self.assertEqual(env.get_secret("HF_TOKEN"), "abc")

    def test_secret_from_dotenv_file(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, ".env").write_text("# comment\nHF_TOKEN='from-file'\n")
            self.assertEqual(env._from_dotenv("HF_TOKEN", root=d), "from-file")
            self.assertIsNone(env._from_dotenv("MISSING", root=d))

    def test_missing_secret_gives_platform_specific_fix(self):
        with mock.patch.dict(os.environ, {**CLEAN_ENV, "KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, clear=True), \
             mock.patch.object(env, "_from_dotenv", return_value=None):
            with self.assertRaises(env.MissingSecret) as ctx:
                env.get_secret("HF_TOKEN")
            self.assertIn("tick it for THIS notebook", str(ctx.exception))

    def test_redact_removes_every_occurrence(self):
        out = env.redact(f"url https://a:{FAKE_TOKEN}@x and again {FAKE_TOKEN}", FAKE_TOKEN)
        self.assertNotIn(FAKE_TOKEN, out)
        self.assertEqual(out.count("[REDACTED]"), 2)

    def test_no_secret_name_uses_reserved_github_prefix(self):
        # Codespaces rejects secret names starting with GITHUB_.
        for names in check_env.SECRETS_BY_PLATFORM.values():
            for n in names:
                self.assertFalse(n.upper().startswith("GITHUB_"), n)


class TestResults(unittest.TestCase):
    def test_saves_json_with_environment(self):
        with tempfile.TemporaryDirectory() as d:
            path = results.save_result("m0_infra", "unit_test", {"x": 1}, root=d)
            rec = json.loads(path.read_text())
            self.assertEqual(rec["data"], {"x": 1})
            for key in ("platform", "timestamp_utc", "python", "packages"):
                self.assertIn(key, rec["environment"])

    def test_rejects_unsafe_names(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("../escape", "a/b", "has space"):
                with self.assertRaises(ValueError):
                    results.save_result("m0_infra", bad, {}, root=d)


class TestHub(unittest.TestCase):
    def test_repo_name_validation(self):
        self.assertEqual(hub.validate_repo_name("ai-lab-m0-smoke"), "ai-lab-m0-smoke")
        for bad in ("", "has space", "a/b", "-starts-with-dash"):
            with self.assertRaises(ValueError):
                hub.validate_repo_name(bad)


class TestGitSync(unittest.TestCase):
    def test_failed_command_never_shows_token(self):
        cmd = [sys.executable, "-c", f"print('{FAKE_TOKEN}'); raise SystemExit(3)"]
        with self.assertRaises(RuntimeError) as ctx:
            gitsync._run(cmd, token=FAKE_TOKEN)
        self.assertNotIn(FAKE_TOKEN, str(ctx.exception))

    def test_clone_and_push_round_trip_leaves_no_token_in_config(self):
        """Real git commands against a local bare repo standing in for GitHub."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            remote, seed, work = d / "remote.git", d / "seed", d / "work"
            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
            subprocess.run(["git", "clone", "-q", str(remote), str(seed)], check=True)
            (seed / "README.md").write_text("seed\n")
            for c in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"], ["push", "-q", "origin", "HEAD:main"]):
                subprocess.run(["git", *c], cwd=seed, check=True)

            with mock.patch.object(gitsync, "authed_url", return_value=str(remote)), \
                 mock.patch.object(gitsync, "public_url", return_value=str(remote)):
                gitsync.clone("me/lab", work, FAKE_TOKEN)
                (work / "results").mkdir()
                (work / "results" / "r.json").write_text("{}")
                self.assertTrue(gitsync.commit_and_push(work, ["results"], "add results", "me/lab", FAKE_TOKEN))
                self.assertFalse(gitsync.commit_and_push(work, ["results"], "again", "me/lab", FAKE_TOKEN))

            log = subprocess.run(["git", "log", "--oneline", "main"], cwd=remote, capture_output=True, text=True).stdout
            self.assertIn("add results", log)
            self.assertNotIn(FAKE_TOKEN, (work / ".git" / "config").read_text())

    def test_commit_left_by_failed_push_is_sent_next_time(self):
        """Reproduces the Kaggle 403: commit succeeds, push is rejected, rerun must still push."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            remote, seed, work = d / "remote.git", d / "seed", d / "work"
            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
            subprocess.run(["git", "clone", "-q", str(remote), str(seed)], check=True)
            (seed / "README.md").write_text("seed\n")
            for c in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"], ["push", "-q", "origin", "HEAD:main"]):
                subprocess.run(["git", *c], cwd=seed, check=True)
            real_run, calls = gitsync._run, {"push": 0}

            def run_with_first_push_rejected(cmd, cwd=None, token=None):
                if cmd[:2] == ["git", "push"]:
                    calls["push"] += 1
                    if calls["push"] == 1:
                        raise RuntimeError("remote: Permission denied (403)")
                return real_run(cmd, cwd=cwd, token=token)

            with mock.patch.object(gitsync, "authed_url", return_value=str(remote)), \
                 mock.patch.object(gitsync, "public_url", return_value=str(remote)), \
                 mock.patch.object(gitsync, "_run", run_with_first_push_rejected):
                gitsync.clone("me/lab", work, FAKE_TOKEN)
                (work / "results").mkdir()
                (work / "results" / "r.json").write_text("{}")
                with self.assertRaises(RuntimeError):
                    gitsync.commit_and_push(work, ["results"], "kaggle results", "me/lab", FAKE_TOKEN)
                # The token's permission is fixed and the cell is rerun: nothing new to commit,
                # but the commit stranded by the failed push must still reach the remote.
                self.assertFalse(gitsync.commit_and_push(work, ["results"], "retry", "me/lab", FAKE_TOKEN))

            log = subprocess.run(["git", "log", "--oneline", "main"], cwd=remote, capture_output=True, text=True).stdout
            self.assertIn("kaggle results", log)

    def test_authed_url_shape(self):
        self.assertEqual(gitsync.authed_url("me/lab", "T"), "https://me:T@github.com/me/lab.git")


class TestMatmulHarness(unittest.TestCase):
    def test_flops_formula(self):
        self.assertEqual(mx.flops(2), 16)
        self.assertEqual(mx.flops(4096), 2 * 4096 ** 3)

    def test_speedup_and_tflops(self):
        def fake(seconds):
            def make(n):
                f = lambda: None  # noqa: E731
                f.seconds = seconds
                return f
            return make
        with mock.patch.object(mx, "time_it", lambda fn, reps: fn.seconds):
            rows = mx.run_experiment({"cpu_fp32": fake(2.0), "gpu_fp16": fake(0.5)}, sizes=[1024])
        gpu = next(r for r in rows if r["backend"] == "gpu_fp16")
        self.assertAlmostEqual(gpu["speedup_vs_cpu"], 4.0)
        self.assertAlmostEqual(gpu["tflops"], 2 * 1024 ** 3 / 0.5 / 1e12)

    def test_failing_backend_is_recorded_not_fatal(self):
        def broken(n):
            raise RuntimeError("format not supported")
        rows = mx.run_experiment({"gpu_bf16": broken}, sizes=[8])
        self.assertIn("error", rows[0])

    def test_numpy_backend_runs(self):
        rows = mx.run_experiment(mx.numpy_backends(), sizes=[32], cpu_repeats=1)
        self.assertGreater(rows[0]["tflops"], 0)


class TestConfigFiles(unittest.TestCase):
    def test_notebook_is_valid_and_holds_no_secrets(self):
        import ast
        nb = json.loads((ROOT / "modules" / "m0_infra" / "bootstrap.ipynb").read_text())
        self.assertEqual(nb["nbformat"], 4)
        sources = ["".join(c["source"]) for c in nb["cells"]]
        joined = "\n".join(sources)
        for pattern in ("hf_", "ghp_", "github_pat_"):
            self.assertNotIn(pattern, joined)
        self.assertIn('secret("GH_TOKEN")', joined)
        for cell, src in zip(nb["cells"], sources):
            if cell["cell_type"] == "code":
                python_only = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
                ast.parse(python_only)  # every code cell must be valid Python

    def test_devcontainer_is_valid_json(self):
        cfg = json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text())
        self.assertIn("download.pytorch.org/whl/cpu", cfg["postCreateCommand"])

    def test_env_file_is_gitignored(self):
        self.assertIn(".env", (ROOT / ".gitignore").read_text().splitlines())


if __name__ == "__main__":
    unittest.main()
