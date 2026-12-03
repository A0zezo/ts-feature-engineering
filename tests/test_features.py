import numpy as np, pytest
from features import build_features, calendar_features, leakage_report

def test_no_peeking():
    y = np.arange(20.0)
    X, t, names = build_features(y, lags=(1,), windows=(3,))
    # row 0 targets y[3]; lag_1 must be y[2], roll_mean_3 must be mean(y[0:3])
    assert t[0] == 3.0
    assert X[0, names.index("lag_1")] == 2.0
    assert X[0, names.index("roll_mean_3")] == pytest.approx(1.0)

def test_shapes_and_names():
    X, t, names = build_features(np.arange(30.0), lags=(1, 7), windows=(7,))
    assert X.shape == (23, 4) and len(names) == 4

def test_invalid_params():
    with pytest.raises(ValueError):
        build_features(np.arange(10.0), lags=(0,))
    with pytest.raises(ValueError):
        build_features(np.arange(10.0), windows=(1,))

def test_calendar_onehot():
    X, names = calendar_features(14, start_dow=6, period=7)
    assert X.shape == (14, 6) and names == [f"dow_{d}" for d in range(1, 7)]
    assert X[0, 5] == 1               # day 6 -> dow_6 column
    assert X[1].sum() == 0            # day 0 -> dropped base level (all zeros)
    assert X[2, 0] == 1               # day 1 -> dow_1
    assert (X.sum(1) <= 1).all()

def test_leakage_report_flags_copy():
    y = np.random.default_rng(0).normal(size=50)
    X = np.column_stack([y, np.random.default_rng(1).normal(size=50)])
    rep = leakage_report(y, X, ["copy", "noise"])
    assert rep[0]["suspicious"] and not rep[1]["suspicious"]

def test_leakage_report_clean():
    y = np.sin(np.arange(60.0))
    X, t, names = build_features(y)
    assert not any(r["suspicious"] for r in leakage_report(t, X, names))
