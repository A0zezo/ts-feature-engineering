import numpy as np
from features import build_features, calendar_features, leakage_report

rng = np.random.default_rng(0)
n = 120
t = np.arange(n)
y = 10 + 3 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.5, n)

X, target, names = build_features(y, lags=(1, 2, 7), windows=(3, 7))
C, cnames = calendar_features(len(target), start_dow=0)
Xf = np.column_stack([X, C]); all_names = names + cnames
print(f"n={n} -> {len(target)} usable rows, {Xf.shape[1]} features: {all_names}")
print(f"first row (t={n-len(target)}): target={target[0]:.2f}  " + "  ".join(f"{nm}={Xf[0,j]:.2f}" for j, nm in enumerate(all_names[:5])))

# leakage check: a clean build flags nothing; a corrupted column must be flagged
rep = leakage_report(target, Xf, all_names)
print("leakage flags (clean build):", [r for r in rep if r["suspicious"]] or "none")
bad = np.column_stack([Xf, target]); rep_bad = leakage_report(target, bad, all_names + ["target_copy"])
print("leakage flags (with target_copy):", [r["feature"] for r in rep_bad if r["suspicious"]])

# leakage-safe train/test split: fit scaler on train only
split = int(0.8 * len(target))
mu, sd = Xf[:split].mean(0), Xf[:split].std(0)
sd[sd == 0] = 1
print(f"scaler fit on first {split} rows only; applied to all {len(target)} rows")
print("scaled test mean (should drift from 0, proving no refit):", np.round(((Xf[split:] - mu) / sd).mean(0)[:3], 3).tolist())
