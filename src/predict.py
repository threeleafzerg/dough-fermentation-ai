from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from train_model import (
    MAX_OBSERVATION_MIN,
    MIN_HEIGHT_DELTA_MM,
    lookup_temp_prediction,
)


def load_weights(weights_path: Path) -> Dict[str, object]:
    return json.loads(Path(weights_path).read_text(encoding="utf-8"))


def predict_single(
    weights: Dict[str, object],
    T_avg_early: float,
    H0_mm: float,
    H_mid_mm: float,
    H_early_mm: float,
    current_elapsed_min: Optional[float] = None,
) -> Dict[str, object]:
    if H0_mm <= 0:
        raise ValueError("H0_mm must be positive")

    window = float(weights["window_minutes"])
    mid = float(weights["mid_minutes"])
    target_ratio = float(weights["target_ratio"])
    elapsed = window if current_elapsed_min is None else float(current_elapsed_min)

    r_mid = H_mid_mm / H0_mm
    r_early = H_early_mm / H0_mm
    slope = (r_early - r_mid) / (window - mid)
    h_delta = H_early_mm - H_mid_mm

    warnings: List[str] = []
    t_lo, t_hi = weights.get("valid_temp_range_c", [24.0, 36.0])
    if T_avg_early < t_lo or T_avg_early > t_hi:
        warnings.append(
            f"Ambient temperature {T_avg_early:.1f}C is outside the modeled range [{t_lo:.0f}, {t_hi:.0f}]C."
        )
    if weights.get("is_demo_weights", False):
        warnings.append("Using SYNTHETIC DEMO weights; replace with real winter-break model_weights.json after Day 8.")

    fixed_total = float(weights["baselines"]["fixed_median"])
    temp_total = lookup_temp_prediction(T_avg_early, weights["baselines"]["temp_lookup"])

    c_valid = slope > 0.0 and h_delta >= MIN_HEIGHT_DELTA_MM
    c_total: Optional[float] = None
    c_reason: Optional[str] = None
    if c_valid:
        cand_c = window + (target_ratio - r_early) / slope
        if window <= cand_c <= MAX_OBSERVATION_MIN:
            c_total = cand_c
        else:
            c_valid = False
            c_reason = f"Extrapolated time {cand_c:.1f} min is outside valid range [{window:.0f}, {MAX_OBSERVATION_MIN:.0f}] min."
    else:
        c_reason = f"Early height change ({h_delta:.2f} mm) is below {MIN_HEIGHT_DELTA_MM:.1f} mm or non-positive."

    raw_features = [float(T_avg_early), float(r_early), float(slope)]
    means = weights["scaler_mean"]
    scales = weights["scaler_scale"]
    w_vec = weights["weights"]
    bias = float(weights["bias"])
    f_names = weights["feature_names"]

    contribs = {}
    rem_d = bias
    for name, x_val, mu, sig, w in zip(f_names, raw_features, means, scales, w_vec):
        c_val = float(w) * ((x_val - float(mu)) / float(sig))
        contribs[name] = c_val
        rem_d += c_val

    d_total_cand = window + rem_d
    d_valid = (rem_d >= 0.0) and (d_total_cand <= MAX_OBSERVATION_MIN)
    d_total = d_total_cand if d_valid else None
    d_reason = None if d_valid else f"Raw Ridge prediction ({d_total_cand:.1f} min) is outside valid bounds; fallback to Method B ({temp_total:.1f} min)."

    def _pack(total: Optional[float], valid: bool, reason: Optional[str] = None) -> Dict[str, object]:
        return {
            "valid": valid,
            "total_min": None if total is None else total,
            "remaining_from_window_min": None if total is None else (total - window),
            "remaining_now_min": None if total is None else max(0.0, total - elapsed),
            "note": reason,
        }

    return {
        "model_version": weights["model_version"],
        "is_demo_weights": bool(weights.get("is_demo_weights", False)),
        "R_mid": r_mid,
        "R_early": r_early,
        "slope_early": slope,
        "elapsed_min": elapsed,
        "feature_contributions_min": contribs,
        "bias_min": bias,
        "methods": {
            "A_fixed": _pack(fixed_total, True),
            "B_temp_lookup": _pack(temp_total, True),
            "C_linear_rate": _pack(c_total, c_valid, c_reason),
            "D_ridge": _pack(d_total, d_valid, d_reason),
        },
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict remaining dough fermentation time from model_weights.json.")
    parser.add_argument("--weights", type=Path, default=Path("models/model_weights.json"))
    parser.add_argument("--temp", type=float, required=True, help="Mean ambient air temperature (C) during early window")
    parser.add_argument("--h0", type=float, required=True, help="Initial 5-point mean height H0 (mm)")
    parser.add_argument("--h-mid", type=float, required=True, help="Mid-window 5-point mean height (mm, default t=10 min)")
    parser.add_argument("--h-early", type=float, required=True, help="Prediction-window 5-point mean height (mm, default t=20 min)")
    parser.add_argument("--elapsed", type=float, default=None, help="Actual current elapsed minutes when reading result")
    args = parser.parse_args()

    w = load_weights(args.weights)
    res = predict_single(w, args.temp, args.h0, args.h_mid, args.h_early, args.elapsed)

    print(f"=== Dough Fermentation Prediction ({res['model_version']}) ===")
    print(f"Computed features: T={args.temp:.1f}C | R_early={res['R_early']:.3f} | slope={res['slope_early']:.4f}/min")
    for name, info in res["methods"].items():
        if info["valid"]:
            print(f"  {name:14s}: total={info['total_min']:5.1f} min | wait from now (t={res['elapsed_min']:.0f}m)={info['remaining_now_min']:5.1f} min")
        else:
            print(f"  {name:14s}: INVALID ({info['note']})")
    print(f"Ridge breakdown (from baseline {res['bias_min']:.1f} min remaining):")
    for fname, cval in res["feature_contributions_min"].items():
        print(f"  {fname:14s}: {cval:+6.2f} min")
    for warn in res["warnings"]:
        print(f"[WARNING] {warn}")


if __name__ == "__main__":
    main()
