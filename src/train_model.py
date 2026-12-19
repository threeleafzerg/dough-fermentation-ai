from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FEATURE_COLS = ["T_avg_early", "R_early", "slope_early"]
CANDIDATE_ALPHAS = [0.1, 1.0, 10.0]
MAX_OBSERVATION_MIN = 240.0
MIN_HEIGHT_DELTA_MM = 2.0


def compute_features(
    df: pd.DataFrame,
    mid_minutes: float = 10.0,
    window_minutes: float = 20.0,
) -> pd.DataFrame:
    out = df.copy()
    dt_span = float(window_minutes) - float(mid_minutes)
    if dt_span <= 0:
        raise ValueError("window_minutes must be greater than mid_minutes")

    for col in ("H0_mm", "H_mid_mm", "H_early_mm", "R_mid", "R_early", "slope_early"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    r_mid_calc = out["H_mid_mm"] / out["H0_mm"]
    r_early_calc = out["H_early_mm"] / out["H0_mm"]

    out["R_mid"] = out["R_mid"].fillna(r_mid_calc) if "R_mid" in out.columns else r_mid_calc
    out["R_early"] = out["R_early"].fillna(r_early_calc) if "R_early" in out.columns else r_early_calc

    slope_calc = (out["R_early"] - out["R_mid"]) / dt_span
    out["slope_early"] = out["slope_early"].fillna(slope_calc) if "slope_early" in out.columns else slope_calc
    return out


def fit_standard_ridge(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    Z = (X - mean) / scale
    bias = float(y.mean())
    y_centered = y - bias
    d = Z.shape[1]
    weights = np.linalg.solve(Z.T @ Z + float(alpha) * np.eye(d), Z.T @ y_centered)
    return mean, scale, weights, bias


def predict_ridge_raw(
    X: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    Z = (X - mean) / scale
    return bias + Z @ weights


def logo_cv_mae(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    alpha: float,
    window_minutes: float = 20.0,
) -> Tuple[float, np.ndarray]:
    groups = train_df["experiment_day_id"].astype(str).values
    unique_groups = list(dict.fromkeys(groups))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct experiment_day_id groups for LeaveOneGroupOut CV")

    X_all = train_df[feature_cols].to_numpy(dtype=float)
    y_all = train_df["T_target_min"].to_numpy(dtype=float) - float(window_minutes)
    oof_preds = np.full(len(train_df), np.nan, dtype=float)

    for g in unique_groups:
        val_mask = groups == g
        tr_mask = ~val_mask
        mean, scale, weights, bias = fit_standard_ridge(X_all[tr_mask], y_all[tr_mask], alpha=alpha)
        oof_preds[val_mask] = predict_ridge_raw(X_all[val_mask], mean, scale, weights, bias)

    mae = float(np.mean(np.abs(oof_preds - y_all)))
    return mae, oof_preds


def build_baselines(train_df: pd.DataFrame) -> Dict[str, object]:
    fixed_median = float(train_df["T_target_min"].median())
    temp_lookup: Dict[str, float] = {}
    for temp_val, grp in train_df.groupby("target_temp_c"):
        key = str(int(round(float(temp_val))))
        temp_lookup[key] = round(float(grp["T_target_min"].median()), 4)
    return {
        "fixed_median": round(fixed_median, 4),
        "temp_lookup": temp_lookup,
    }


def lookup_temp_prediction(temp_c: float, temp_lookup: Dict[str, float]) -> float:
    nearest_key = min(temp_lookup.keys(), key=lambda k: abs(float(k) - float(temp_c)))
    return float(temp_lookup[nearest_key])


def evaluate_four_methods(
    df_eval: pd.DataFrame,
    artifact: Dict[str, object],
) -> Dict[str, object]:
    if df_eval.empty:
        return {"test_count": 0, "mae_by_method": {}, "per_batch": []}

    window = float(artifact["window_minutes"])
    target_ratio = float(artifact["target_ratio"])
    mean = np.asarray(artifact["scaler_mean"], dtype=float)
    scale = np.asarray(artifact["scaler_scale"], dtype=float)
    weights = np.asarray(artifact["weights"], dtype=float)
    bias = float(artifact["bias"])
    fixed_med = float(artifact["baselines"]["fixed_median"])
    temp_lookup = artifact["baselines"]["temp_lookup"]

    method_errors: Dict[str, List[float]] = {
        "A_fixed": [],
        "B_temp_lookup": [],
        "C_linear_rate": [],
        "D_ridge": [],
    }
    signed_errors: Dict[str, List[float]] = {k: [] for k in method_errors}
    per_batch = []

    for _, row in df_eval.iterrows():
        actual = float(row["T_target_min"])
        t_avg = float(row["T_avg_early"])
        r_early = float(row["R_early"])
        slope = float(row["slope_early"])
        h_delta = float(row["H_early_mm"]) - float(row["H_mid_mm"])

        pred_a = fixed_med
        pred_b = lookup_temp_prediction(t_avg, temp_lookup)

        pred_c: Optional[float] = None
        if slope > 0.0 and h_delta >= MIN_HEIGHT_DELTA_MM:
            cand_c = window + (target_ratio - r_early) / slope
            if window <= cand_c <= MAX_OBSERVATION_MIN:
                pred_c = float(cand_c)

        rem_d = float(predict_ridge_raw(np.array([[t_avg, r_early, slope]]), mean, scale, weights, bias)[0])
        pred_d: Optional[float] = None
        cand_d = window + rem_d
        if rem_d >= 0.0 and cand_d <= MAX_OBSERVATION_MIN:
            pred_d = float(cand_d)

        preds = {
            "A_fixed": pred_a,
            "B_temp_lookup": pred_b,
            "C_linear_rate": pred_c,
            "D_ridge": pred_d,
        }
        batch_entry = {
            "batch_id": str(row["batch_id"]),
            "target_temp_c": float(row["target_temp_c"]),
            "T_avg_early": round(t_avg, 3),
            "actual_min": round(actual, 3),
            "predictions_min": {},
            "errors_min": {},
        }
        for name, val in preds.items():
            if val is not None:
                err = val - actual
                method_errors[name].append(abs(err))
                signed_errors[name].append(err)
                batch_entry["predictions_min"][name] = round(val, 3)
                batch_entry["errors_min"][name] = round(err, 3)
            else:
                batch_entry["predictions_min"][name] = None
                batch_entry["errors_min"][name] = None
        per_batch.append(batch_entry)

    mae_by_method = {
        k: (round(float(np.mean(v)), 4) if v else None) for k, v in method_errors.items()
    }
    bias_by_method = {
        k: (round(float(np.mean(v)), 4) if v else None) for k, v in signed_errors.items()
    }
    max_err_by_method = {
        k: (round(float(np.max(v)), 4) if v else None) for k, v in method_errors.items()
    }
    valid_counts = {k: len(v) for k, v in method_errors.items()}

    return {
        "test_count": len(df_eval),
        "valid_counts": valid_counts,
        "mae_by_method": mae_by_method,
        "bias_by_method": bias_by_method,
        "max_error_by_method": max_err_by_method,
        "per_batch": per_batch,
    }


def train_and_export(
    csv_path: Path,
    out_path: Path,
    model_version: str = "v1.0",
    mid_minutes: float = 10.0,
    window_minutes: float = 20.0,
    target_ratio: float = 1.80,
    is_demo: Optional[bool] = None,
    created_at: Optional[str] = None,
) -> Dict[str, object]:
    csv_path = Path(csv_path)
    out_path = Path(out_path)
    raw = pd.read_csv(csv_path)
    df = compute_features(raw, mid_minutes=mid_minutes, window_minutes=window_minutes)

    ok_mask = (df["status"].astype(str).str.lower() == "ok") & df["T_target_min"].notna()
    df_ok = df[ok_mask].copy()
    train_df = df_ok[df_ok["split"] == "train"].reset_index(drop=True)
    test_df = df_ok[df_ok["split"] == "test"].reset_index(drop=True)

    if len(train_df) < 4:
        raise ValueError(f"Need at least 4 valid train batches, found {len(train_df)}")

    cv_results: Dict[str, float] = {}
    best_alpha = CANDIDATE_ALPHAS[0]
    best_cv_mae = float("inf")
    for alpha in CANDIDATE_ALPHAS:
        mae, _ = logo_cv_mae(train_df, FEATURE_COLS, alpha=alpha, window_minutes=window_minutes)
        cv_results[str(alpha)] = round(mae, 4)
        if mae < best_cv_mae:
            best_cv_mae = mae
            best_alpha = alpha

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["T_target_min"].to_numpy(dtype=float) - float(window_minutes)
    mean, scale, weights, bias = fit_standard_ridge(X_train, y_train, alpha=best_alpha)

    if is_demo is None:
        notes_blob = " ".join(raw["notes"].fillna("").astype(str).tolist())
        is_demo = ("SYNTHETIC_DEMO_ONLY" in notes_blob) or ("demo" in csv_path.name.lower())

    artifact: Dict[str, object] = {
        "model_version": model_version,
        "is_demo_weights": bool(is_demo),
        "data_source": str(csv_path.as_posix()),
        "created_at": created_at or dt.date.today().isoformat(),
        "target_ratio": float(target_ratio),
        "mid_minutes": float(mid_minutes),
        "window_minutes": float(window_minutes),
        "valid_temp_range_c": [24.0, 36.0],
        "feature_names": FEATURE_COLS,
        "scaler_mean": [round(float(v), 6) for v in mean],
        "scaler_scale": [round(float(v), 6) for v in scale],
        "weights": [round(float(v), 6) for v in weights],
        "bias": round(float(bias), 6),
        "alpha": float(best_alpha),
        "cv_results": cv_results,
        "train_count": int(len(train_df)),
        "cv_mae_minutes": round(float(best_cv_mae), 4),
        "baselines": build_baselines(train_df),
    }
    artifact["evaluation_summary"] = evaluate_four_methods(test_df, artifact)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Physics-Informed Ridge dough fermentation predictor.")
    parser.add_argument("--data", type=Path, default=Path("data/demo_sample_data.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/model_weights.json"))
    parser.add_argument("--version", type=str, default="v0.1-demo-synthetic")
    parser.add_argument("--mid-min", type=float, default=10.0)
    parser.add_argument("--window-min", type=float, default=20.0)
    parser.add_argument("--target-ratio", type=float, default=1.80)
    parser.add_argument("--created-at", type=str, default=None)
    args = parser.parse_args()

    artifact = train_and_export(
        csv_path=args.data,
        out_path=args.out,
        model_version=args.version,
        mid_minutes=args.mid_min,
        window_minutes=args.window_min,
        target_ratio=args.target_ratio,
        created_at=args.created_at,
    )
    print(f"Saved weights to {args.out} (version={artifact['model_version']}, demo={artifact['is_demo_weights']})")
    print(f"Selected Ridge alpha={artifact['alpha']}, LOGO CV MAE={artifact['cv_mae_minutes']:.2f} min")
    print(f"Standardized weights {dict(zip(artifact['feature_names'], artifact['weights']))}, bias={artifact['bias']:.2f}")
    eval_sum = artifact["evaluation_summary"]
    if eval_sum["test_count"] > 0:
        print(f"Holdout Test ({eval_sum['test_count']} batches) MAE by method: {eval_sum['mae_by_method']}")


if __name__ == "__main__":
    main()
