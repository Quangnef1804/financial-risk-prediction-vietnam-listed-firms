"""
Pipeline suy luan: so tai chinh goc -> 6 bien -> transform (frozen) -> cong OOD.

Nguyen tac train/serve nhat quan: dung DUNG cong thuc feature va DUNG tham so
winsorize/log da dong bang tu luc train (nap qua serving_config.json), khong refit.
"""

from __future__ import annotations

import math

import pandas as pd

FEATURE_ORDER = ["CR", "ROS", "DS", "TAT", "SIZE", "is_HNX"]


def compute_raw_ratios(req) -> dict[str, float]:
    """So goc -> ty so goc (truoc transform). Cong thuc khop process_financial_data.py."""
    return {
        "CR": req.current_assets / req.short_term_debt,   # kha nang thanh toan hien hanh
        "ROS": req.pre_tax_profit / req.revenue,          # loi nhuan tren doanh thu
        "DS": req.total_liabilities / req.revenue,        # no tren doanh thu
        "TAT": req.revenue / req.total_assets,            # vong quay tai san
        "SIZE": math.log(req.total_assets),               # ln(tong tai san)
    }


def apply_transforms(raw: dict[str, float], cfg: dict) -> dict[str, float]:
    """Winsorize (ROS, TAT) roi log1p (CR, TAT) — dung tham so da fit tren train."""
    winsor = cfg["transforms"]["winsorize"]
    log_cols = set(cfg["transforms"]["log1p"])
    f = dict(raw)

    for col in ("ROS", "TAT"):
        if col in winsor:
            lo, hi = winsor[col]["lo"], winsor[col]["hi"]
            f[col] = min(max(f[col], lo), hi)

    for col in ("CR", "TAT"):
        if col in log_cols:
            f[col] = math.log1p(f[col])

    return f


def is_hnx_values(exchange: str, base_rate: float) -> list[int]:
    """HNX/HOSE -> mot gia tri; UNLISTED -> [0, 1] de marginalize (lay trung binh)."""
    if exchange == "HNX":
        return [1]
    if exchange == "HOSE":
        return [0]
    return [0, 1]


def build_model_frame(feat: dict[str, float], is_hnx: int) -> pd.DataFrame:
    row = {**feat, "is_HNX": is_hnx}
    return pd.DataFrame([row])[FEATURE_ORDER]


def domain_check(feat: dict[str, float], total_assets: float, cfg: dict) -> tuple[str, list[str]]:
    """
    Cong OOD: khong chan, chi ha do tin cay + canh bao.
    - Kiem tra tung feature so voi envelope [p01, p99] cua tap train.
    - Kiem tra don vi qua total_assets (bat loi nhap ty dong thay vi dong).
    """
    warnings: list[str] = []
    ood: list[str] = []
    env = cfg["feature_envelope"]

    for col in ("CR", "ROS", "DS", "TAT", "SIZE"):
        lo, hi = env[col]["p01"], env[col]["p99"]
        if feat[col] < lo or feat[col] > hi:
            ood.append(col)

    rta = cfg["raw_total_assets"]
    if total_assets < rta["p01"]:
        warnings.append(
            f"Tổng tài sản = {total_assets:.3e} nhỏ hơn vùng dữ liệu train (p01={rta['p01']:.3e}). "
            f"Kiểm tra đơn vị: API yêu cầu VND (đồng), không phải tỷ đồng."
        )

    if ood:
        warnings.append(
            "Các biến ngoài vùng dữ liệu train (p01-p99): " + ", ".join(ood)
            + ". Kết quả có độ tin cậy thấp, nên diễn giải thận trọng."
        )

    confidence = "low" if (ood or warnings) else "high"
    return confidence, warnings
