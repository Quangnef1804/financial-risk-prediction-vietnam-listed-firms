"""
[Offline - chay 1 lan] Sinh serving_config.json cho API.

Gom moi thu API can vao MOT file JSON (vai KB) de luc khoi dong chi phai load JSON,
khong dung lai file CSV/Excel train. Day la "serving contract" - nguon su that duy nhat
cho: don vi tien te, tham so bien doi (winsorize/log), envelope de kiem tra OOD,
nguong phan loai, va base-rate is_HNX.

Chay lai file nay moi khi train/preprocess/calibrate thay doi.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREP_DIR = PROJECT_ROOT / "src" / "output" / "preprocessing"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "src" / "output" / "models"
DEFAULT_SUPERVISED = PROJECT_ROOT / "Data" / "train" / "DATA_SUPERVISED.xlsx"

FEATURES = ["CR", "ROS", "DS", "TAT", "SIZE", "is_HNX"]
RAW_RATIO_COLS = ["CR", "ROS", "DS", "TAT", "SIZE"]
UNIT = "VND"
CURRENCY_NOTE = (
    "Tat ca so tien nhap vao API PHAI cung don vi Dong (VND). "
    "Tap train dung don vi Dong; total_assets trung vi ~1.33e12."
)


def pct_dict(series: pd.Series, pcts: dict[str, float]) -> dict[str, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    out = {name: float(np.quantile(clean, q)) for name, q in pcts.items()}
    out["min"] = float(clean.min())
    out["max"] = float(clean.max())
    out["median"] = float(clean.median())
    return out


def build_config(prep_dir: Path, models_dir: Path, supervised_path: Path) -> dict:
    prep_cfg = json.loads((prep_dir / "preprocessing_config.json").read_text(encoding="utf-8"))

    # Envelope trong KHONG GIAN POST-TRANSFORM (dung cai model thuc su nhin thay)
    X_train = pd.read_csv(prep_dir / "X_train.csv")
    env_pcts = {"p01": 0.01, "p05": 0.05, "p95": 0.95, "p99": 0.99}
    feature_envelope = {col: pct_dict(X_train[col], env_pcts) for col in FEATURES}

    # total_assets = exp(SIZE) — SIZE khong bi log-transform lai, dung de kiem tra don vi
    total_assets = np.exp(pd.to_numeric(X_train["SIZE"], errors="coerce").dropna())
    raw_total_assets = pct_dict(total_assets, {"p01": 0.01, "p99": 0.99})

    is_hnx_base_rate = float(pd.to_numeric(X_train["is_HNX"], errors="coerce").mean())

    # Thong ke ty so GOC (truoc transform) — phuc vu dien giai rule-based.
    # Doc tu DATA_SUPERVISED (loc cong ty tai chinh cho khop tap train).
    raw_ratio_stats: dict[str, dict[str, float]] = {}
    if supervised_path.exists():
        sup = pd.read_excel(supervised_path)
        if "is_finance" in sup.columns:
            sup = sup.loc[~sup["is_finance"].fillna(False).astype(bool)]
        raw_pcts = {"p05": 0.05, "p25": 0.25, "p75": 0.75, "p95": 0.95}
        for col in RAW_RATIO_COLS:
            if col in sup.columns:
                raw_ratio_stats[col] = pct_dict(sup[col], raw_pcts)

    # Nguong + phuong phap tu artifact da hieu chuan (nguon su that)
    artifact = joblib.load(models_dir / "xgboost_calibrated_model.pkl")
    threshold = float(artifact.get("threshold", 0.5))
    calibration_method = artifact.get("calibration_method", "unknown")

    return {
        "features": FEATURES,
        "unit": UNIT,
        "currency_note": CURRENCY_NOTE,
        "threshold": threshold,
        "calibration_method": calibration_method,
        "target_definition": "target=1 khi ROS nam sau < 0.05 (rui ro suy giam sinh loi)",
        "transforms": {
            "order": "winsorize -> log1p",
            "winsorize": prep_cfg.get("winsorize_params", {}),
            "log1p": [c for c, info in prep_cfg.get("log_plan", {}).items() if info.get("apply")],
        },
        "feature_envelope": feature_envelope,
        "raw_ratio_stats": raw_ratio_stats,
        "raw_total_assets": raw_total_assets,
        "is_HNX_base_rate": is_hnx_base_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh serving_config.json cho API.")
    parser.add_argument("--prep-dir", type=str, default=str(DEFAULT_PREP_DIR))
    parser.add_argument("--models-dir", type=str, default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--supervised", type=str, default=str(DEFAULT_SUPERVISED))
    parser.add_argument("--out", type=str, default=None, help="Mac dinh: <models-dir>/serving_config.json")
    args = parser.parse_args()

    prep_dir = Path(args.prep_dir)
    models_dir = Path(args.models_dir)
    out_path = Path(args.out) if args.out else models_dir / "serving_config.json"

    config = build_config(prep_dir, models_dir, Path(args.supervised))
    out_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Da sinh serving_config.json:")
    print(f"  -> {out_path}")
    print(f"  unit={config['unit']} | threshold={config['threshold']} | "
          f"method={config['calibration_method']} | is_HNX_base_rate={config['is_HNX_base_rate']:.3f}")
    print(f"  features={config['features']}")
    print(f"  raw_total_assets: min={config['raw_total_assets']['min']:.3e} "
          f"median={config['raw_total_assets']['median']:.3e} max={config['raw_total_assets']['max']:.3e}")


if __name__ == "__main__":
    main()
