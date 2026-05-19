import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu

# -----------------------------
# Configuration
# -----------------------------
CSV = "results_runs_n10.csv"
OUT_TXT = "statistical_test_results.txt"

OURS = "PairVPR+FF (ours)"
BASELINES = ["FoL", "UniPR-3D", "EDTformer"]
METRICS = ["PSNR", "SSIM", "LPIPS"]
KS = [50, 70, 100]


# -----------------------------
# Effect size: Cliff's Delta
# -----------------------------
def cliffs_delta(x, y):
    n, m = len(x), len(y)
    gt = sum(xi > yj for xi in x for yj in y)
    lt = sum(xi < yj for xi in x for yj in y)
    return (gt - lt) / (n * m)


# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(CSV)

results = []

for k in KS:
    for metric in METRICS:
        ours = df[
            (df.method == OURS) &
            (df.k == k) &
            (df.metric == metric)
        ].sort_values("run")["value"].values

        for base in BASELINES:
            base_vals = df[
                (df.method == base) &
                (df.k == k) &
                (df.metric == metric)
            ].sort_values("run")["value"].values

            # Direction of test
            if metric in ["PSNR", "SSIM"]:
                alternative = "greater"
            else:  # LPIPS
                alternative = "less"

            # Non-parametric tests
            w_stat, w_p = wilcoxon(
                ours, base_vals, alternative=alternative
            )

            u_stat, u_p = mannwhitneyu(
                ours, base_vals, alternative=alternative
            )

            delta = cliffs_delta(ours, base_vals)

            results.append({
                "k": k,
                "metric": metric,
                "baseline": base,
                "wilcoxon_p": w_p,
                "mannwhitney_p": u_p,
                "cliffs_delta": delta
            })


# -----------------------------
# Write results to TXT
# -----------------------------
with open(OUT_TXT, "w") as f:
    f.write("Non-parametric statistical comparison\n")
    f.write("PairVPR+FF (ours) vs baselines\n")
    f.write("10 runs, one-sided tests\n\n")

    for r in results:
        f.write(f"k = {r['k']}, metric = {r['metric']}, baseline = {r['baseline']}\n")
        f.write(f"  Wilcoxon p-value      : {r['wilcoxon_p']:.6f}\n")
        f.write(f"  Mann–Whitney p-value : {r['mannwhitney_p']:.6f}\n")
        f.write(f"  Cliff's delta        : {r['cliffs_delta']:.3f}\n")
        f.write("\n")

print(f"Statistical test results written to '{OUT_TXT}'")
