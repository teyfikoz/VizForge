"""Pydantic v2 schemas for VizForge — MCP + FastAPI integration."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class ChartDataSchema(BaseModel):
    chart_type: str
    title: Optional[str]
    x_label: Optional[str]
    y_label: Optional[str]
    data_points: int
    plotly_json: dict
    summary: str


class InsightSchema(BaseModel):
    insight_type: str
    description: str
    metric: Optional[str]
    value: Optional[float]
    significance: str


class DataInsightsSchema(BaseModel):
    dataset_name: str
    row_count: int
    column_count: int
    insights: list[InsightSchema]
    summary: str


class AnomalySchema(BaseModel):
    column: str
    anomaly_indices: list[int]
    anomaly_count: int
    anomaly_rate: float
    summary: str


class ChartRecommendationSchema(BaseModel):
    recommended_type: str
    reason: str
    x_column: Optional[str]
    y_column: Optional[str]
    alternatives: list[str]


__all__ = [
    "ChartDataSchema",
    "InsightSchema",
    "DataInsightsSchema",
    "AnomalySchema",
    "ChartRecommendationSchema",
]
