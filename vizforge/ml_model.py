"""
VizForge ML Model — Chart Type Recommender
Lazy-loads ONNX model from HuggingFace Hub.
Recommends optimal chart type based on dataset characteristics.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)

HF_REPO    = "teyfikoz/vizforge-chart-recommender"
CACHE_DIR  = Path.home() / ".cache" / "vizforge"
CHART_TYPES = ["bar", "line", "scatter", "pie", "heatmap", "map", "histogram", "area"]


def _rule_based_recommend(n_numeric_cols: int, n_categorical_cols: int,
                           has_time_series: bool, has_geo: bool,
                           n_unique_cats: int, is_ratio_data: bool) -> str:
    if has_geo:
        return "map"
    if has_time_series:
        return "line"
    if is_ratio_data and n_unique_cats <= 7:
        return "pie"
    if n_numeric_cols >= 2 and n_categorical_cols == 0:
        return "scatter"
    if n_numeric_cols > 5:
        return "heatmap"
    if n_categorical_cols == 0:
        return "histogram"
    if n_unique_cats <= 12:
        return "bar"
    return "area"


class ChartRecommenderLoader:
    """
    Lazy-loads the VizForge chart type recommender from HuggingFace Hub.
    Falls back gracefully to rule-based recommendation.
    """

    def __init__(self):
        self._session = None
        self._loaded = False

    def _try_load(self) -> bool:
        if self._loaded:
            return self._session is not None
        try:
            from huggingface_hub import hf_hub_download
            import onnxruntime as ort
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path = hf_hub_download(repo_id=HF_REPO, filename="chart_recommender.onnx",
                                   cache_dir=str(CACHE_DIR))
            self._session = ort.InferenceSession(path)
            self._loaded = True
            return True
        except Exception as e:
            logger.debug(f"VizForge ML model unavailable: {e}")
            self._loaded = True
            return False

    def recommend(self, n_numeric_cols: int = 3, n_categorical_cols: int = 1,
                  n_rows: int = 1000, has_time_series: bool = False,
                  has_geo: bool = False, n_unique_cats: int = 5,
                  has_negative: bool = False, is_ratio_data: bool = False) -> dict:
        """
        Recommend the optimal chart type for a dataset.

        Parameters
        ----------
        n_numeric_cols    : number of numeric columns in the dataset
        n_categorical_cols: number of categorical columns
        n_rows            : number of rows in the dataset
        has_time_series   : dataset includes a time/date column
        has_geo           : dataset includes lat/lon or geo codes
        n_unique_cats     : unique values in the primary categorical column
        has_negative      : numeric data includes negative values
        is_ratio_data     : data represents parts of a whole (percentages, shares)

        Returns
        -------
        dict with recommended chart type, alternatives, and explanation
        """
        if not self._try_load():
            chart = _rule_based_recommend(n_numeric_cols, n_categorical_cols,
                                           has_time_series, has_geo, n_unique_cats, is_ratio_data)
            return {"recommended": chart, "source": "rule_based"}

        import numpy as np
        log_rows = math.log10(max(n_rows, 1) + 1)
        X = np.array([[float(n_numeric_cols), float(n_categorical_cols), log_rows,
                       float(has_time_series), float(has_geo), float(n_unique_cats),
                       float(has_negative), float(is_ratio_data)]], dtype=np.float32)
        outputs = self._session.run(None, {"float_input": X})
        pred_label = int(outputs[0][0])
        proba = list(outputs[1][0].values()) if isinstance(outputs[1][0], dict) else list(outputs[1][0])

        sorted_charts = sorted(zip(CHART_TYPES, proba), key=lambda x: -x[1])
        recommended = sorted_charts[0][0]
        alternatives = [c for c, _ in sorted_charts[1:4]]

        return {
            "recommended": recommended,
            "confidence": round(float(sorted_charts[0][1]), 3),
            "alternatives": alternatives,
            "probabilities": {c: round(float(p), 3) for c, p in zip(CHART_TYPES, proba)},
            "source": "ml_onnx",
        }
