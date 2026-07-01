"""
Model registry — nap va cache artifact MOT lan luc khoi dong.

Nap tu serving_config.json (contract) + xgboost_calibrated_model.pkl (model + threshold).
Suy luan la stateless: khong tinh lai gi tu du lieu nguoi dung.
"""

from __future__ import annotations

from pathlib import Path
import json

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "src" / "output" / "models"


class Registry:
    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.config: dict | None = None
        self.model = None
        self.base_estimators: list | None = None
        self.features: list[str] | None = None
        self.threshold: float | None = None
        self._explainers = None

    def load(self) -> "Registry":
        cfg_path = self.models_dir / "serving_config.json"
        art_path = self.models_dir / "xgboost_calibrated_model.pkl"

        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Thieu {cfg_path}. Chay: python src/api/build_serving_config.py"
            )
        if not art_path.exists():
            raise FileNotFoundError(
                f"Thieu {art_path}. Chay: python src/calibrate_xgboost.py"
            )

        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        artifact = joblib.load(art_path)
        self.model = artifact["model"]
        self.features = list(self.config["features"])
        self.threshold = float(self.config["threshold"])
        # 5 base estimator ben trong CalibratedClassifierCV (dung cho averaged TreeSHAP)
        self.base_estimators = [cc.estimator for cc in self.model.calibrated_classifiers_]
        return self

    def get_explainers(self):
        """Lazy khoi tao TreeExplainer (chi import shap khi that su can)."""
        if self._explainers is None:
            import shap
            self._explainers = [shap.TreeExplainer(est) for est in self.base_estimators]
        return self._explainers


_registry: Registry | None = None


def get_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry().load()
    return _registry
