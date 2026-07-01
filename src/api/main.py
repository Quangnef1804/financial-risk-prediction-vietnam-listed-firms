"""
FastAPI app — du doan rui ro tai chinh cho doanh nghiep niem yet VN.

Endpoints:
    GET  /health         — liveness + trang thai model
    GET  /model/info     — feature, threshold, don vi, envelope tom tat
    POST /predict        — du doan 1 doanh nghiep (query ?explain=none|shap)
    POST /predict/batch  — du doan nhieu doanh nghiep

Chay:
    uvicorn api.main:app --app-dir src --reload
Swagger UI: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from api.registry import get_registry
from api.schemas import PredictRequest, PredictResponse
from api import pipeline, explain

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_registry()  # nap & cache artifact ngay khi khoi dong
    yield


app = FastAPI(
    title="Financial Risk Prediction API",
    version="1.0.0",
    description=(
        "Du doan rui ro suy giam sinh loi (ROS nam sau < 5%) cho DN niem yet VN. "
        "MOI so tien nhap theo don vi VND (dong)."
    ),
    lifespan=lifespan,
)


def run_prediction(req: PredictRequest, do_shap: bool) -> PredictResponse:
    reg = get_registry()
    cfg = reg.config

    raw = pipeline.compute_raw_ratios(req)
    feat = pipeline.apply_transforms(raw, cfg)
    confidence, warnings = pipeline.domain_check(feat, req.total_assets, cfg)

    # Du doan: HNX/HOSE dung dung is_HNX; UNLISTED lay trung binh 2 kich ban
    hnx_vals = pipeline.is_hnx_values(req.exchange.value, cfg["is_HNX_base_rate"])
    probs = []
    for h in hnx_vals:
        frame = pipeline.build_model_frame(feat, h)
        probs.append(float(reg.model.predict_proba(frame)[0, 1]))
    probability = float(np.mean(probs))

    if len(hnx_vals) > 1:
        warnings.append(
            "Doanh nghiệp chưa niêm yết: is_HNX không xác định, kết quả là trung bình "
            "2 kịch bản HNX và HOSE. Sai số do sàn niêm yết là nhỏ nhưng vẫn nên lưu ý."
        )

    label = "Risk" if probability >= reg.threshold else "Non-risk"
    explanation = explain.rule_based(raw, cfg)
    bench = explain.benchmark(raw, cfg)
    recs = explain.recommendations(raw, cfg)

    shap_out = None
    if do_shap:
        explain_hnx = 0 if len(hnx_vals) > 1 else hnx_vals[0]
        frame = pipeline.build_model_frame(feat, explain_hnx)
        shap_out = explain.shap_contributions(frame, reg)

    return PredictResponse(
        probability=round(probability, 4),
        label=label,
        threshold=reg.threshold,
        confidence=confidence,
        exchange_used=req.exchange.value,
        raw_ratios={k: round(v, 6) for k, v in raw.items()},
        features={k: round(feat[k], 6) for k in ("CR", "ROS", "DS", "TAT", "SIZE")},
        benchmark=bench,
        explanation=explanation,
        recommendations=recs,
        shap=shap_out,
        warnings=warnings,
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    reg = get_registry()
    return {
        "status": "ok",
        "model_loaded": reg.model is not None,
        "threshold": reg.threshold,
        "calibration_method": reg.config.get("calibration_method"),
    }


@app.get("/model/info")
def model_info() -> dict:
    reg = get_registry()
    cfg = reg.config
    return {
        "features": cfg["features"],
        "threshold": reg.threshold,
        "unit": cfg["unit"],
        "currency_note": cfg["currency_note"],
        "calibration_method": cfg["calibration_method"],
        "target_definition": cfg["target_definition"],
        "is_HNX_base_rate": cfg["is_HNX_base_rate"],
        "raw_total_assets_range": {
            "min": cfg["raw_total_assets"]["min"],
            "median": cfg["raw_total_assets"]["median"],
            "max": cfg["raw_total_assets"]["max"],
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(
    req: PredictRequest,
    explain: str = Query("none", pattern="^(none|shap)$", description="none | shap"),
) -> PredictResponse:
    return run_prediction(req, do_shap=(explain == "shap"))


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(
    reqs: list[PredictRequest],
    explain: str = Query("none", pattern="^(none|shap)$"),
) -> list[PredictResponse]:
    return [run_prediction(r, do_shap=(explain == "shap")) for r in reqs]
