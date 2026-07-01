"""
Dien giai ket qua.

- rule_based: mac dinh, khong dependency nang. So ty so goc voi nguong nghiep vu /
  phan vi dan so, giai thich bang ngon ngu de hieu.
- shap_contributions: opt-in. Trung binh TreeSHAP tren dung 5 base estimator cua
  CalibratedClassifierCV -> trung thuc voi ensemble (khong dung proxy model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from api.pipeline import FEATURE_ORDER

# Nhan va chieu "tot" cua tung ty so — phuc vu benchmark, radar va de xuat.
RATIO_META = {
    "CR": {"label": "Thanh khoan hien hanh (CR)", "good": "high"},
    "ROS": {"label": "Bien loi nhuan (ROS)", "good": "high"},
    "DS": {"label": "No tren doanh thu (DS)", "good": "low"},
    "TAT": {"label": "Vong quay tai san (TAT)", "good": "high"},
    "SIZE": {"label": "Quy mo (SIZE)", "good": "neutral"},
}


def _percentile(value: float, stats: dict) -> float:
    """Vi tri percentile (0-100) cua value trong phan phoi train, noi suy tuyen tinh."""
    anchors = []
    for p, key in [(1.0, "min"), (5.0, "p05"), (25.0, "p25"), (50.0, "median"),
                   (75.0, "p75"), (95.0, "p95"), (99.0, "max")]:
        if key in stats:
            anchors.append((p, float(stats[key])))
    anchors = [a for i, a in enumerate(anchors) if i == 0 or a[1] >= anchors[i - 1][1]]
    if value <= anchors[0][1]:
        return anchors[0][0]
    if value >= anchors[-1][1]:
        return anchors[-1][0]
    for (p0, x0), (p1, x1) in zip(anchors, anchors[1:]):
        if x0 <= value <= x1:
            return p0 if x1 == x0 else p0 + (p1 - p0) * (value - x0) / (x1 - x0)
    return 50.0


def benchmark(raw: dict[str, float], cfg: dict) -> dict[str, dict]:
    """So tung ty so goc voi dan so train: tra ve value, percentile, median."""
    stats = cfg.get("raw_ratio_stats", {})
    out: dict[str, dict] = {}
    for k in ("CR", "ROS", "DS", "TAT", "SIZE"):
        if k in stats:
            out[k] = {
                "value": float(raw[k]),
                "percentile": round(_percentile(raw[k], stats[k]), 1),
                "median": float(stats[k]["median"]),
            }
    return out


def recommendations(raw: dict[str, float], cfg: dict) -> list[str]:
    """De xuat hanh dong theo nhung ty so dang keo rui ro len."""
    stats = cfg.get("raw_ratio_stats", {})
    recs: list[str] = []

    if raw["ROS"] < 0.05:
        recs.append("Biên lợi nhuận thấp (ROS dưới 5%): rà soát giá vốn và chi phí hoạt động để cải thiện lợi nhuận trên doanh thu.")
    if raw["CR"] < 1.0:
        recs.append("Thanh khoản ngắn hạn yếu (CR dưới 1): tăng tài sản ngắn hạn hoặc cơ cấu lại nợ ngắn hạn để giảm áp lực chi trả.")
    if "DS" in stats and raw["DS"] > stats["DS"]["p75"]:
        recs.append("Đòn bẩy cao (DS cao hơn 75% doanh nghiệp): cân nhắc giảm nợ hoặc tăng doanh thu để hạ tỷ lệ nợ trên doanh thu.")
    if "TAT" in stats and raw["TAT"] < stats["TAT"]["p25"]:
        recs.append("Hiệu quả dùng tài sản thấp (TAT thấp): tối ưu vòng quay tài sản, thanh lý tài sản kém hiệu quả.")

    if not recs:
        recs.append("Các chỉ số ở vùng an toàn: duy trì biên lợi nhuận và cơ cấu nợ hiện tại, theo dõi định kỳ.")
    return recs


def rule_based(raw: dict[str, float], cfg: dict) -> list[str]:
    """Dien giai theo nghiep vu. target=1 khi ROS nam sau < 0.05."""
    stats = cfg.get("raw_ratio_stats", {})
    msgs: list[str] = []

    ros = raw["ROS"]
    if ros < 0.05:
        msgs.append(f"ROS = {ros:.3f} thấp (dưới ngưỡng 0.05) — đẩy rủi ro suy giảm sinh lợi lên.")
    else:
        msgs.append(f"ROS = {ros:.3f} từ 0.05 trở lên — yếu tố giảm rủi ro.")

    cr = raw["CR"]
    if cr < 1.0:
        msgs.append(f"CR = {cr:.2f} < 1: tài sản ngắn hạn không đủ phủ nợ ngắn hạn — tăng rủi ro thanh khoản.")
    else:
        msgs.append(f"CR = {cr:.2f} >= 1: thanh khoản ngắn hạn ở mức an toàn.")

    if "DS" in stats and raw["DS"] > stats["DS"]["p75"]:
        msgs.append(f"DS = {raw['DS']:.2f} cao hơn 75% doanh nghiệp — nợ lớn so với doanh thu, tăng rủi ro.")
    if "TAT" in stats and raw["TAT"] < stats["TAT"]["p25"]:
        msgs.append(f"TAT = {raw['TAT']:.2f} thấp hơn 25% doanh nghiệp — hiệu quả dùng tài sản kém, tăng rủi ro.")

    return msgs


def shap_contributions(model_frame: pd.DataFrame, registry) -> list[dict]:
    """Trung binh TreeSHAP tren 5 base estimator. model_frame: 1 dong, dung FEATURE_ORDER."""
    explainers = registry.get_explainers()
    per_model = []
    for expl in explainers:
        sv = np.asarray(expl.shap_values(model_frame))
        per_model.append(sv[0])
    mean_sv = np.mean(per_model, axis=0)

    out = []
    for i, feat in enumerate(FEATURE_ORDER):
        val = float(model_frame.iloc[0, i])
        contrib = float(mean_sv[i])
        out.append({
            "feature": feat,
            "value": val,
            "shap": contrib,
            "direction": "tang rui ro" if contrib > 0 else "giam rui ro",
        })
    out.sort(key=lambda d: abs(d["shap"]), reverse=True)
    return out
