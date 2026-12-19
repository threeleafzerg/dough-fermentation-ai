import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_model import (
    compute_features,
    fit_standard_ridge,
    predict_ridge_raw,
    logo_cv_mae,
    train_and_export,
)
from predict import load_weights, predict_single


def test_compute_features_from_heights():
    df = pd.DataFrame({
        "H0_mm": [30.0],
        "H_mid_mm": [31.5],
        "H_early_mm": [34.5],
        "R_mid": [np.nan],
        "R_early": [np.nan],
        "slope_early": [np.nan],
    })
    out = compute_features(df, mid_minutes=10, window_minutes=20)
    assert out.loc[0, "R_mid"] == pytest.approx(1.05, abs=1e-9)
    assert out.loc[0, "R_early"] == pytest.approx(1.15, abs=1e-9)
    assert out.loc[0, "slope_early"] == pytest.approx(0.01, abs=1e-9)


def test_fit_standard_ridge_exact_closed_form():
    X = np.array([
        [26.0, 1.11, 0.007],
        [30.0, 1.18, 0.011],
        [34.0, 1.25, 0.015],
        [26.2, 1.13, 0.008],
        [30.1, 1.19, 0.012],
        [34.2, 1.26, 0.016],
    ])
    y = np.array([78.0, 52.0, 34.0, 74.0, 49.0, 31.0])
    mean, scale, weights, bias = fit_standard_ridge(X, y, alpha=1.0)

    Z = (X - mean) / scale
    expected_w = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(3), Z.T @ (y - y.mean()))
    assert np.allclose(weights, expected_w, atol=1e-12)
    assert bias == pytest.approx(float(y.mean()), abs=1e-12)
    assert all(w < 0 for w in weights)

    preds = predict_ridge_raw(X, mean, scale, weights, bias)
    assert np.mean(np.abs(preds - y)) < 2.0


def test_logo_cv_holds_out_full_experiment_day():
    df = pd.read_csv(ROOT / "data" / "demo_sample_data.csv")
    df = compute_features(df, mid_minutes=10, window_minutes=20)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    cv_mae, oof_preds = logo_cv_mae(
        train_df,
        feature_cols=["T_avg_early", "R_early", "slope_early"],
        alpha=1.0,
        window_minutes=20,
    )
    assert len(oof_preds) == 12
    assert cv_mae > 0 and cv_mae < 10.0


def test_train_and_export_deterministic_and_schema(tmp_path):
    out1 = tmp_path / "w1.json"
    out2 = tmp_path / "w2.json"
    demo_csv = ROOT / "data" / "demo_sample_data.csv"

    art1 = train_and_export(demo_csv, out1, model_version="v0.1-test", created_at="2026-12-18")
    art2 = train_and_export(demo_csv, out2, model_version="v0.1-test", created_at="2026-12-18")

    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    data = json.loads(out1.read_text(encoding="utf-8"))

    required_keys = {
        "model_version",
        "is_demo_weights",
        "data_source",
        "created_at",
        "target_ratio",
        "mid_minutes",
        "window_minutes",
        "valid_temp_range_c",
        "feature_names",
        "scaler_mean",
        "scaler_scale",
        "weights",
        "bias",
        "alpha",
        "cv_results",
        "train_count",
        "cv_mae_minutes",
        "baselines",
        "evaluation_summary",
    }
    assert required_keys.issubset(data.keys())
    assert data["is_demo_weights"] is True
    assert data["train_count"] == 12
    assert all(w < 0 for w in data["weights"])
    assert data["evaluation_summary"]["mae_by_method"]["D_ridge"] < data["evaluation_summary"]["mae_by_method"]["A_fixed"]
    assert art1["alpha"] == art2["alpha"]


def test_predict_single_contributions_and_guards(tmp_path):
    out = tmp_path / "weights.json"
    train_and_export(ROOT / "data" / "demo_sample_data.csv", out, model_version="v0.1-test", created_at="2026-12-18")
    weights = load_weights(out)

    res = predict_single(weights, T_avg_early=30.0, H0_mm=32.0, H_mid_mm=34.2, H_early_mm=37.8, current_elapsed_min=23.0)
    assert res["R_early"] == pytest.approx(37.8 / 32.0, abs=1e-6)
    assert res["methods"]["D_ridge"]["valid"] is True
    contrib_sum = weights["bias"] + sum(res["feature_contributions_min"].values())
    assert contrib_sum == pytest.approx(res["methods"]["D_ridge"]["remaining_from_window_min"], abs=1e-9)
    assert res["methods"]["D_ridge"]["remaining_now_min"] == pytest.approx(
        res["methods"]["D_ridge"]["total_min"] - 23.0, abs=1e-9
    )

    # Guard test: tiny height delta (<2mm) invalidates Method C linear extrapolation
    res_small = predict_single(weights, T_avg_early=22.0, H0_mm=32.0, H_mid_mm=32.5, H_early_mm=33.0)
    assert res_small["methods"]["C_linear_rate"]["valid"] is False
    assert len(res_small["warnings"]) >= 1
