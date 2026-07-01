"""
Pydantic schema cho request/response.

QUAN TRONG - don vi tien te: MOI so tien phai cung don vi Dong (VND), giong tap train.
Cac bien ty so (CR/ROS/DS/TAT) khong doi theo don vi, nhung SIZE = ln(tong tai san)
thi CO -> nhap sai don vi (vi du ty dong) se lam SIZE lech va du bao sai.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Exchange(str, Enum):
    HNX = "HNX"
    HOSE = "HOSE"
    UNLISTED = "UNLISTED"  # chua niem yet -> is_HNX khong xac dinh, se marginalize


class PredictRequest(BaseModel):
    revenue: float = Field(..., description="Doanh thu thuan (VND)", examples=[1.0e12])
    pre_tax_profit: float = Field(..., description="Loi nhuan truoc thue (VND), co the am", examples=[8.0e10])
    current_assets: float = Field(..., ge=0, description="Tai san ngan han (VND)", examples=[5.0e11])
    short_term_debt: float = Field(..., gt=0, description="No ngan han (VND)", examples=[3.0e11])
    total_assets: float = Field(..., gt=0, description="Tong tai san (VND)", examples=[2.0e12])
    total_liabilities: float = Field(..., ge=0, description="Tong no phai tra (VND)", examples=[9.0e11])
    exchange: Exchange = Field(default=Exchange.UNLISTED, description="San niem yet: HNX | HOSE | UNLISTED")

    @field_validator("revenue")
    @classmethod
    def revenue_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("revenue phai > 0 (don vi VND) de tinh ROS/DS/TAT.")
        return v


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap: float
    direction: str  # "tang rui ro" | "giam rui ro"


class BenchmarkItem(BaseModel):
    value: float
    percentile: float = Field(..., description="Vi tri trong phan phoi doanh nghiep train (0-100)")
    median: float


class PredictResponse(BaseModel):
    probability: float = Field(..., description="Xac suat rui ro da hieu chuan (0..1)")
    label: str = Field(..., description="Risk | Non-risk")
    threshold: float
    confidence: str = Field(..., description="high | low (theo kiem tra mien du lieu)")
    exchange_used: str
    raw_ratios: dict[str, float] = Field(..., description="CR, ROS, DS, TAT, SIZE (goc, truoc transform)")
    features: dict[str, float] = Field(..., description="Vector feature dua vao model (sau transform)")
    benchmark: dict[str, BenchmarkItem] = Field(default_factory=dict, description="So sanh voi dan so train (cho radar)")
    explanation: list[str]
    recommendations: list[str] = Field(default_factory=list)
    shap: list[FeatureContribution] | None = None
    warnings: list[str] = Field(default_factory=list)
