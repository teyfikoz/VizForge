"""Pydantic v2 schemas for VizForge — MCP + FastAPI integration."""
from __future__ import annotations

from pydantic import BaseModel


class ChartDataSchema(BaseModel):
    chart_type: str
    title: str | None
    x_label: str | None
    y_label: str | None
    data_points: int
    plotly_json: dict
    summary: str


class InsightSchema(BaseModel):
    insight_type: str
    description: str
    metric: str | None
    value: float | None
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
    x_column: str | None
    y_column: str | None
    alternatives: list[str]


__all__ = [
    "ChartDataSchema",
    "InsightSchema",
    "DataInsightsSchema",
    "AnomalySchema",
    "ChartRecommendationSchema",
]
