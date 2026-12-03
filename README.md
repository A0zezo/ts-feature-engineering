# ts-feature-engineering

Leakage-safe feature engineering for time series: lag features, rolling means/stds computed only from points strictly before the target, day-of-week one-hots, a leakage report that flags any feature perfectly correlated with the target, and a train-only scaler pattern.

## Real output (python demo.py, synthetic daily series n=120, weekly seasonality)

```
n=120 -> 113 usable rows, 13 features: ['lag_1', 'lag_2', 'lag_7', 'roll_mean_3', 'roll_std_3', 'roll_mean_7', 'roll_std_7', 'dow_1', 'dow_2', 'dow_3', 'dow_4', 'dow_5', 'dow_6']
first row (t=7): target=10.47  lag_1=8.31  lag_2=7.26  lag_7=10.06  roll_mean_3=8.00  roll_std_3=0.53
leakage flags (clean build): none
leakage flags (with target_copy): ['target_copy']
scaler fit on first 90 rows only; applied to all 113 rows
scaled test mean (should drift from 0, proving no refit): [-0.177, -0.142, -0.129]
```

## What the output shows

- Row t uses y[t-1], y[t-2], y[t-7] and rolling stats over windows ending at t-1. Nothing touches the target step; the test suite checks the exact alignment numerically.
- The leakage report catches a planted target copy and stays quiet on the clean build.
- The scaler is fit on the train slice only; the scaled test mean drifting from 0 is expected and proves there was no refit.

## Honest limits

- The correlation-based leakage check catches copies, not subtle leakage (e.g. a rolling stat that accidentally includes the target). Alignment tests are the real defense.
- Calendar features assume a daily series; other frequencies need their own periods.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 6 tests
```
