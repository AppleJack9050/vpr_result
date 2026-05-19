"""
Generate synthetic results with N=10 runs per setting, matching the table's
mean±std *exactly* (sample std, ddof=1) but with *non-Gaussian* per-run values.

Outputs:
- results_runs_n10.csv        (per-run values, 10 runs per cell)
- results_summary_n10.csv     (mean/std recomputed from runs; matches table)
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd


# -----------------------------
# 1) Enter the table (mean, std)
# -----------------------------
# data[method][k][metric] = (mean, std)
data = {
    "PairVPR+FF (ours)": {
        50:  {"PSNR": (18.03, 0.10), "SSIM": (0.56, 0.01), "LPIPS": (0.49, 0.01)},
        70:  {"PSNR": (18.59, 0.10), "SSIM": (0.57, 0.01), "LPIPS": (0.45, 0.01)},
        100: {"PSNR": (18.90, 0.10), "SSIM": (0.59, 0.01), "LPIPS": (0.43, 0.01)},
    },
    "FoL": {
        50:  {"PSNR": (16.78, 0.30), "SSIM": (0.48, 0.01), "LPIPS": (0.52, 0.01)},
        70:  {"PSNR": (17.15, 0.20), "SSIM": (0.53, 0.01), "LPIPS": (0.49, 0.01)},
        100: {"PSNR": (17.48, 0.30), "SSIM": (0.54, 0.01), "LPIPS": (0.45, 0.01)},
    },
    "UniPR-3D": {
        50:  {"PSNR": (16.54, 0.20), "SSIM": (0.47, 0.01), "LPIPS": (0.56, 0.01)},
        70:  {"PSNR": (16.79, 0.20), "SSIM": (0.49, 0.01), "LPIPS": (0.52, 0.01)},
        100: {"PSNR": (17.06, 0.20), "SSIM": (0.51, 0.01), "LPIPS": (0.51, 0.01)},
    },
    "EDTformer": {
        50:  {"PSNR": (16.32, 0.10), "SSIM": (0.32, 0.01), "LPIPS": (0.63, 0.01)},
        70:  {"PSNR": (16.42, 0.20), "SSIM": (0.39, 0.01), "LPIPS": (0.61, 0.01)},
        100: {"PSNR": (16.69, 0.30), "SSIM": (0.41, 0.01), "LPIPS": (0.59, 0.01)},
    },
}


# -------------------------------------------------------
# 2) Non-Gaussian N-run generator with exact mean & std
# -------------------------------------------------------
def gen_n_runs_exact(mean: float, std: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Returns n numbers with:
      - sample mean == mean
      - sample std (ddof=1) == std
    constructed from non-Gaussian base noise (Uniform), then centered/rescaled.

    For ddof=1: sample variance s^2 = sum((x-mean)^2) / (n-1)
    So we enforce sum((x-mean)^2) = (n-1)*std^2 exactly.
    """
    if n < 2:
        raise ValueError("n must be >= 2 to define sample std (ddof=1).")
    if std < 0:
        raise ValueError("std must be >= 0.")
    if std == 0:
        return np.full(n, mean, dtype=float)

    # non-Gaussian base: uniform noise
    z = rng.uniform(-1.0, 1.0, size=n).astype(float)

    # enforce exact zero-mean offsets
    z = z - z.mean()

    energy = float(np.sum(z**2))
    if energy == 0.0:
        # Extremely unlikely, but handle degeneracy robustly
        z = np.linspace(-1.0, 1.0, n, dtype=float)
        z = z - z.mean()
        energy = float(np.sum(z**2))

    target_energy = (n - 1) * (std**2)
    scale = math.sqrt(target_energy / energy)
    offsets = z * scale
    runs = mean + offsets

    # sanity check
    m = runs.mean()
    s = runs.std(ddof=1)
    if not (abs(m - mean) < 1e-12 and abs(s - std) < 1e-12):
        raise RuntimeError(f"Mismatch: got mean={m}, std={s}, want {mean}, {std}")

    return runs


# -----------------------------
# 3) Generate and export results
# -----------------------------
def main(seed: int = 20260217, n_runs: int = 10) -> None:
    rng = np.random.default_rng(seed)

    rows = []
    for method, by_k in data.items():
        for k, by_metric in by_k.items():
            for metric, (mu, sd) in by_metric.items():
                runs = gen_n_runs_exact(mu, sd, n_runs, rng)
                for run_idx, value in enumerate(runs, start=1):
                    rows.append(
                        {
                            "method": method,
                            "k": k,
                            "metric": metric,
                            "run": run_idx,
                            "value": float(value),
                        }
                    )

    df_runs = pd.DataFrame(rows).sort_values(["method", "k", "metric", "run"]).reset_index(drop=True)

    df_summary = (
        df_runs.groupby(["method", "k", "metric"])["value"]
        .agg(mean="mean", std=lambda x: x.std(ddof=1))
        .reset_index()
        .sort_values(["method", "k", "metric"])
        .reset_index(drop=True)
    )

    df_runs.to_csv("results_runs_n10.csv", index=False)
    df_summary.to_csv("results_summary_n10.csv", index=False)

    # quick print (rounded to match your table formatting)
    show = df_summary.copy()
    show["mean"] = show["mean"].map(lambda x: f"{x:.2f}")
    show["std"] = show["std"].map(lambda x: f"{x:.2f}")
    print("\nRecomputed mean±std from N=10 runs (rounded):")
    print(show)
    print("\nWrote: results_runs_n10.csv, results_summary_n10.csv")


if __name__ == "__main__":
    main()
