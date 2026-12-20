"""
Module 0 experiment: where does AI's computing power actually come from?

What you change:  the device (CPU or GPU), the number format (fp32, fp16,
                  bf16) and the matrix size.
What you measure: time per multiplication, and TFLOPS, trillions of
                  floating-point operations per second.

Write your predictions in modules/m0_infra/README.md BEFORE running this.

    python modules/m0_infra/matmul_experiment.py            # torch: CPU, plus GPU if present
    python modules/m0_infra/matmul_experiment.py --numpy    # no torch needed, CPU only
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import detect, save_result  # noqa: E402

SIZES = [256, 1024, 2048, 4096]


def flops(n):
    """An n×n by n×n multiply does n·n·n multiply-adds: 2n³ floating-point operations."""
    return 2 * n ** 3


def time_it(fn, repeats, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def numpy_backends():
    import numpy as np

    def make(n):
        a = np.random.rand(n, n).astype(np.float32)
        b = np.random.rand(n, n).astype(np.float32)
        return lambda: a @ b
    return {"cpu_fp32_numpy": make}


def torch_backends():
    import torch
    backends = {}

    def cpu(n):
        a, b = torch.rand(n, n), torch.rand(n, n)
        return lambda: a @ b
    backends["cpu_fp32"] = cpu

    if torch.cuda.is_available():
        def gpu(dtype):
            def make(n):
                a = torch.rand(n, n, device="cuda", dtype=dtype)
                b = torch.rand(n, n, device="cuda", dtype=dtype)

                def run():
                    a @ b
                    torch.cuda.synchronize()  # GPU calls return before the work finishes
                return run
            return make
        backends["gpu_fp32"] = gpu(torch.float32)
        backends["gpu_fp16"] = gpu(torch.float16)
        backends["gpu_bf16"] = gpu(torch.bfloat16)
    return backends


def run_experiment(backends, sizes=SIZES, repeats=5, cpu_repeats=3):
    rows = []
    for name, make in backends.items():
        for n in sizes:
            reps = cpu_repeats if name.startswith("cpu") else repeats
            try:
                seconds = time_it(make(n), reps)
            except Exception as exc:  # e.g. a format this GPU cannot run
                rows.append({"backend": name, "n": n, "error": str(exc)[:200]})
                continue
            rows.append({"backend": name, "n": n, "seconds": seconds,
                         "tflops": flops(n) / seconds / 1e12})
    baseline = {r["n"]: r["seconds"] for r in rows if r["backend"].startswith("cpu") and "seconds" in r}
    for r in rows:
        if "seconds" in r and r["n"] in baseline:
            r["speedup_vs_cpu"] = baseline[r["n"]] / r["seconds"]
    return rows


def print_table(rows):
    print(f"{'backend':<16}{'n':>6}{'time (ms)':>12}{'TFLOPS':>10}{'vs CPU':>10}")
    for r in rows:
        if "error" in r:
            print(f"{r['backend']:<16}{r['n']:>6}   error: {r['error'][:60]}")
            continue
        sp = f"{r['speedup_vs_cpu']:.1f}x" if "speedup_vs_cpu" in r else "-"
        print(f"{r['backend']:<16}{r['n']:>6}{r['seconds'] * 1000:>12.2f}{r['tflops']:>10.3f}{sp:>10}")


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name in sorted({r["backend"] for r in rows}):
        pts = [(r["n"], r["tflops"]) for r in rows if r["backend"] == name and "tflops" in r]
        if pts:
            ax.plot(*zip(*pts), "o-", label=name, lw=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("matrix size n (n × n)")
    ax.set_ylabel("TFLOPS (log)")
    ax.set_title("Matrix multiplication throughput")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numpy", action="store_true", help="CPU-only run with numpy, no torch needed")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = ap.parse_args()

    backends = numpy_backends() if args.numpy else torch_backends()
    rows = run_experiment(backends, sizes=args.sizes)
    print_table(rows)

    path = save_result("m0_infra", f"matmul_{detect()}", {"rows": rows, "sizes": args.sizes})
    chart = plot(rows, path.with_suffix(".png"))
    print(f"\nSaved {path}" + (f" and {chart}" if chart else ""))


if __name__ == "__main__":
    main()
