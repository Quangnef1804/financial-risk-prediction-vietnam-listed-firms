"""
Probability Calibration cho XGBoost.

Van de:
    XGBoost duoc tune theo F2 (thien recall) + scale_pos_weight de can bang class,
    nen xac suat tho tu predict_proba KHONG phan anh dung ty le rui ro thuc te.
    Ung dung API se hien thi "% rui ro" cho nguoi dung -> con so do phai dang tin.

Buoc nay:
    1. Boc XGBoost (max_depth=3, lr=0.01 - dung best_params da chon) bang
       sklearn.calibration.CalibratedClassifierCV, thu ca 'isotonic' va 'sigmoid'.
    2. Ve Calibration Curve so sanh: uncalibrated vs isotonic vs sigmoid, kem Brier score.
    3. Tim lai threshold toi uu (uu tien F2) TREN MO HINH DA HIEU CHUAN, thay cho 0.36 cu.
    4. Luu artifact da hieu chuan (xgboost_calibrated_model.pkl) san sang cho API.

Nguyen tac chong ro ri:
    - CalibratedClassifierCV fit tren TRAIN only (cv=5 noi bo).
    - Threshold tune bang OOF tren TRAIN (nested CV), khong cham TEST.
    - Moi metric bao cao deu tren TEST.

Tai su dung logic tu train_models.py (khong lap lai code):
    load_preprocessed_bundle, resolve_preprocessed_dir, require_xgboost,
    get_scale_pos_weight, tune_threshold_from_oof, safe_predict_scores,
    evaluate_model, save_artifact, GRID_SEARCH_BETA.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

import train_models as tm


BASE_INPUT = "raw"  # XGBoost dung dataset raw (winsorize + log, chua scale)
OLD_THRESHOLD = 0.36  # threshold cu (uncalibrated) de so sanh
CALIBRATION_BINS = 10

FALLBACK_XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.01,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

PLOT_COLORS = {"uncalibrated": "#E45756", "isotonic": "#4C78A8", "sigmoid": "#54A24B"}


def load_best_xgb_params(models_dir: Path) -> dict:
    """Lay best_params cua XGBoost tu training_summary.json neu co."""
    summary_path = models_dir / "training_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for row in summary.get("results", []):
                if str(row.get("model", "")).lower() == "xgboost":
                    return json.loads(row["best_params"])
        except Exception:
            pass
    return dict(FALLBACK_XGB_PARAMS)


def make_base_factory(best_params: dict, scale_pos_weight: float):
    """Tra ve ham tao XGBClassifier moi (chua fit) voi dung cau hinh da chon."""
    XGBClassifier = tm.require_xgboost()

    def factory():
        return XGBClassifier(
            **best_params,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
            scale_pos_weight=scale_pos_weight,
        )

    return factory


def calibration_points(y_true, scores, n_bins: int):
    from sklearn.calibration import calibration_curve
    frac_pos, mean_pred = calibration_curve(y_true, scores, n_bins=n_bins, strategy="uniform")
    return mean_pred, frac_pos


def evaluate_calibrated(method: str, base_factory, X_tr, y_tr, X_te, y_te) -> dict:
    """
    Hieu chuan bang mot phuong phap (isotonic/sigmoid), tune threshold theo F2 tren
    TRAIN (OOF), roi danh gia tren TEST. Tra ve metrics + scores + threshold + Brier.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss

    # 1) Threshold tuning: nested OOF tren train (khong cham test)
    cal_for_oof = CalibratedClassifierCV(estimator=base_factory(), method=method, cv=5)
    best_t, thr_stats = tm.tune_threshold_from_oof(cal_for_oof, X_tr, y_tr)

    # 2) Fit final tren toan bo train
    cal = CalibratedClassifierCV(estimator=base_factory(), method=method, cv=5)
    cal.fit(X_tr, y_tr)

    # 3) Danh gia tren test tai threshold moi
    metrics, _, y_score = tm.evaluate_model(cal, X_te, y_te, threshold=best_t)
    scores = y_score.to_numpy(dtype=float)
    brier = float(brier_score_loss(y_te, scores))

    return {
        "method": method,
        "model": cal,
        "threshold": float(best_t),
        "threshold_stats": thr_stats,
        "brier": brier,
        "scores": scores,
        "metrics": metrics,
    }


def plot_calibration_curves(y_te, curves: list[dict], output_path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1, label="Perfect calibration")

    for c in curves:
        mean_pred, frac_pos = calibration_points(y_te, c["scores"], CALIBRATION_BINS)
        ax.plot(
            mean_pred, frac_pos, marker="o", linewidth=2,
            color=PLOT_COLORS.get(c["label"], None),
            label=f"{c['label']} (Brier={c['brier']:.4f})",
        )

    ax.set_title("Calibration Curve - XGBoost", fontsize=14, fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (thuc te)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_metric_block(title: str, threshold: float, brier: float, metrics: dict) -> None:
    print(f"\n--- {title} (threshold={threshold:.2f}) ---")
    print(f"Brier score : {brier:.4f}  (thap hon = hieu chuan tot hon)")
    print(f"AUC-ROC     : {metrics['auc']:.4f}")
    print(f"F2-score    : {metrics['f2']:.4f}")
    print(f"Precision   : {metrics['precision']:.4f}")
    print(f"Recall      : {metrics['recall']:.4f}")
    print(f"Specificity : {metrics['specificity']:.4f}")
    print(f"Accuracy    : {metrics['accuracy']:.4f}")


def run_calibration(
    preprocessed_dir: str | None,
    models_dir: str | None,
    method: str,
    save_method: str,
) -> dict:
    from sklearn.metrics import brier_score_loss

    bundle = tm.load_preprocessed_bundle(tm.resolve_preprocessed_dir(preprocessed_dir))
    resolved_models_dir = tm.env_resolve_directory(
        models_dir, tm.DEFAULT_MODELS_ENV_VAR, Path("src") / tm.DEFAULT_OUTPUT_SUBDIR
    )
    resolved_models_dir.mkdir(parents=True, exist_ok=True)

    # XGBoost dung dataset raw
    X_tr, X_te = bundle["X_train_raw"], bundle["X_test_raw"]
    y_tr, y_te = bundle["y_train"], bundle["y_test"]

    best_params = load_best_xgb_params(resolved_models_dir)
    spw = tm.get_scale_pos_weight(y_tr)
    base_factory = make_base_factory(best_params, spw)

    print("=" * 68)
    print("PROBABILITY CALIBRATION - XGBoost")
    print("=" * 68)
    print(f"Train rows={len(X_tr)} | Test rows={len(X_te)}")
    print(f"Best params      : {best_params}")
    print(f"scale_pos_weight : {spw:.4f}")
    print(f"Methods          : {method}")

    # ---- Baseline: uncalibrated tai threshold cu 0.36 ----
    base = base_factory()
    base.fit(X_tr, y_tr)
    unc_metrics, _, unc_score = tm.evaluate_model(base, X_te, y_te, threshold=OLD_THRESHOLD)
    unc_scores = unc_score.to_numpy(dtype=float)
    unc_brier = float(brier_score_loss(y_te, unc_scores))
    print_metric_block("UNCALIBRATED (threshold cu)", OLD_THRESHOLD, unc_brier, unc_metrics)

    # ---- Cac phuong phap hieu chuan ----
    methods = ["isotonic", "sigmoid"] if method == "both" else [method]
    results: dict[str, dict] = {}
    for m in methods:
        print(f"\n>>> Dang hieu chuan bang '{m}' (nested OOF de tune threshold)...")
        res = evaluate_calibrated(m, base_factory, X_tr, y_tr, X_te, y_te)
        results[m] = res
        print_metric_block(f"CALIBRATED [{m}]", res["threshold"], res["brier"], res["metrics"])

    # ---- Chon phuong phap: theo Brier thap nhat (neu save_method=auto) ----
    if save_method == "auto":
        chosen = min(results.keys(), key=lambda k: results[k]["brier"])
    else:
        if save_method not in results:
            raise ValueError(f"save_method='{save_method}' khong nam trong methods da chay: {list(results)}")
        chosen = save_method
    chosen_res = results[chosen]

    print("\n" + "=" * 68)
    print(f"KET LUAN: chon '{chosen}' (Brier={chosen_res['brier']:.4f})")
    print("=" * 68)
    print(f"Threshold moi (calibrated) : {chosen_res['threshold']:.2f}   (cu = {OLD_THRESHOLD})")
    print("So sanh Brier score (thap hon = tot hon):")
    print(f"  uncalibrated : {unc_brier:.4f}")
    for m, res in results.items():
        tag = "  <== chon" if m == chosen else ""
        print(f"  {m:12s} : {res['brier']:.4f}{tag}")

    # ---- Ve calibration curve ----
    curves = [{"label": "uncalibrated", "scores": unc_scores, "brier": unc_brier}]
    for m, res in results.items():
        curves.append({"label": m, "scores": res["scores"], "brier": res["brier"]})
    plot_path = plot_calibration_curves(y_te, curves, resolved_models_dir / "plots" / "calibration_xgboost.png")
    print(f"\nSaved calibration curve: {plot_path}")

    # ---- Luu artifact da hieu chuan (san sang cho API) ----
    artifact = {
        "model": chosen_res["model"],
        "threshold": chosen_res["threshold"],
        "features": bundle["features"],
        "input_data": BASE_INPUT,
        "scale_pos_weight": spw,
        "calibrated": True,
        "calibration_method": chosen,
        "base_params": best_params,
    }
    artifact_path = resolved_models_dir / "xgboost_calibrated_model.pkl"
    tm.save_artifact(artifact, artifact_path)
    print(f"Saved calibrated model : {artifact_path}")

    # ---- Luu summary JSON ----
    summary = {
        "task": "probability_calibration",
        "base_model": "XGBoost",
        "base_params": best_params,
        "scale_pos_weight": spw,
        "old_threshold": OLD_THRESHOLD,
        "chosen_method": chosen,
        "chosen_threshold": chosen_res["threshold"],
        "brier": {
            "uncalibrated": unc_brier,
            **{m: res["brier"] for m, res in results.items()},
        },
        "uncalibrated_at_old_threshold": {"threshold": OLD_THRESHOLD, **unc_metrics},
        "calibrated": {
            m: {"threshold": res["threshold"], "brier": res["brier"], **res["metrics"]}
            for m, res in results.items()
        },
        "note": (
            "CalibratedClassifierCV fit tren train (cv=5), threshold tune bang OOF tren "
            "train, metric bao cao tren test. Artifact luu tai xgboost_calibrated_model.pkl."
        ),
    }
    summary_path = resolved_models_dir / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved calibration summary: {summary_path}")

    return summary


def main() -> None:
    tm.ensure_utf8_output()
    tm.load_env()

    parser = argparse.ArgumentParser(description="Probability calibration cho XGBoost.")
    parser.add_argument("--preprocessed-dir", type=str, default=None,
                        help="Thu muc output preprocessing (mac dinh theo .env).")
    parser.add_argument("--models-dir", type=str, default=None,
                        help="Thu muc models (doc best_params, luu artifact + plot + summary).")
    parser.add_argument("--method", choices=["isotonic", "sigmoid", "both"], default="both",
                        help="Phuong phap hieu chuan (mac dinh: both -> so sanh ca hai).")
    parser.add_argument("--save-method", choices=["isotonic", "sigmoid", "auto"], default="auto",
                        help="Phuong phap luu lam artifact. 'auto' = chon theo Brier thap nhat.")
    args = parser.parse_args()

    try:
        run_calibration(
            preprocessed_dir=args.preprocessed_dir,
            models_dir=args.models_dir,
            method=args.method,
            save_method=args.save_method,
        )
    except Exception as exc:
        print(f"\n[FATAL] {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
