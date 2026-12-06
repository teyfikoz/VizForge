"""FastMCP server for VizForge — exposes data visualization to LLM agents."""
from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from mcp.server.fastmcp import FastMCP

from . import BarChart, LineChart, ScatterPlot, __version__
from .schemas import (
    ChartDataSchema,
    ChartRecommendationSchema,
    DataInsightsSchema,
    InsightSchema,
)

mcp = FastMCP(
    "VizForge",
    instructions=(
        f"VizForge v{__version__} — interactive data visualization. "
        "Tools: create bar/line/scatter charts from data, get data insights, "
        "recommend chart types, detect anomalies."
    ),
)


def _build_df(labels: list[Any], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"label": labels, "value": values})


@mcp.tool()
def create_bar_chart(
    labels: list[str],
    values: list[float],
    title: str = "Bar Chart",
    x_label: str = "Category",
    y_label: str = "Value",
    orientation: str = "v",
) -> dict:
    """
    Create a bar chart from categorical data.

    Args:
        labels: Category labels (x-axis by default)
        values: Numeric values for each label
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        orientation: 'v' (vertical) or 'h' (horizontal)

    Returns:
        ChartDataSchema with Plotly JSON for rendering
    """
    try:
        df = _build_df(labels, values)
        bc = BarChart(title=title, orientation=orientation)
        bc.plot(df, x="label", y="value")
        plotly_dict = bc.to_dict()
        return ChartDataSchema(
            chart_type="bar",
            title=title,
            x_label=x_label,
            y_label=y_label,
            data_points=len(labels),
            plotly_json=plotly_dict,
            summary=f"Bar chart '{title}': {len(labels)} categories, range {min(values):.1f}–{max(values):.1f}",
        ).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def create_line_chart(
    x_values: list[Any],
    y_values: list[float],
    title: str = "Line Chart",
    x_label: str = "X",
    y_label: str = "Y",
) -> dict:
    """
    Create a line chart for trend or time-series data.

    Args:
        x_values: X-axis values (dates, labels, or numbers)
        y_values: Y-axis numeric values
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label

    Returns:
        ChartDataSchema with Plotly JSON
    """
    try:
        df = pd.DataFrame({"x": x_values, "y": y_values})
        lc = LineChart(title=title)
        lc.plot(df, x="x", y="y")
        return ChartDataSchema(
            chart_type="line",
            title=title,
            x_label=x_label,
            y_label=y_label,
            data_points=len(x_values),
            plotly_json=lc.to_dict(),
            summary=f"Line chart '{title}': {len(x_values)} points",
        ).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def create_scatter_plot(
    x_values: list[float],
    y_values: list[float],
    labels: Optional[list[str]] = None,
    title: str = "Scatter Plot",
    x_label: str = "X",
    y_label: str = "Y",
) -> dict:
    """
    Create a scatter plot for correlation analysis.

    Args:
        x_values: X-axis numeric values
        y_values: Y-axis numeric values
        labels: Optional point labels
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label

    Returns:
        ChartDataSchema with Plotly JSON
    """
    try:
        data: dict = {"x": x_values, "y": y_values}
        if labels:
            data["label"] = labels
        df = pd.DataFrame(data)
        sc = ScatterPlot(title=title)
        sc.plot(df, x="x", y="y")
        return ChartDataSchema(
            chart_type="scatter",
            title=title,
            x_label=x_label,
            y_label=y_label,
            data_points=len(x_values),
            plotly_json=sc.to_dict(),
            summary=f"Scatter plot '{title}': {len(x_values)} points",
        ).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_data_insights(
    labels: list[str],
    values: list[float],
    dataset_name: str = "dataset",
) -> dict:
    """
    Analyze a dataset and return statistical insights.

    Args:
        labels: Category or time labels
        values: Numeric values
        dataset_name: Name for the dataset

    Returns:
        DataInsightsSchema with min, max, mean, trend, and anomaly signals
    """
    try:
        import statistics as stats_module

        mean_v = sum(values) / len(values) if values else 0.0
        min_v, max_v = min(values), max(values)
        try:
            stdev_v = stats_module.stdev(values)
        except Exception:
            stdev_v = 0.0

        insights = [
            InsightSchema(
                insight_type="range",
                description=f"Values range from {min_v:.2f} to {max_v:.2f}",
                metric="range",
                value=max_v - min_v,
                significance="info",
            ),
            InsightSchema(
                insight_type="mean",
                description=f"Mean value: {mean_v:.2f}",
                metric="mean",
                value=mean_v,
                significance="info",
            ),
        ]

        if stdev_v > 0:
            outliers = [v for v in values if abs(v - mean_v) > 2 * stdev_v]
            if outliers:
                insights.append(InsightSchema(
                    insight_type="outlier",
                    description=f"{len(outliers)} potential outlier(s) detected",
                    metric="outlier_count",
                    value=float(len(outliers)),
                    significance="warning" if len(outliers) > 1 else "info",
                ))

        if len(values) >= 2:
            trend_dir = "increasing" if values[-1] > values[0] else "decreasing"
            insights.append(InsightSchema(
                insight_type="trend",
                description=f"Overall trend is {trend_dir} from {values[0]:.2f} to {values[-1]:.2f}",
                metric="trend",
                value=values[-1] - values[0],
                significance="info",
            ))

        return DataInsightsSchema(
            dataset_name=dataset_name,
            row_count=len(values),
            column_count=2,
            insights=[i.model_dump() for i in insights],
            summary=f"{dataset_name}: {len(values)} rows, mean={mean_v:.2f}, range={min_v:.2f}–{max_v:.2f}",
        ).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool()
def recommend_chart_type(
    data_description: str,
    x_type: str = "category",
    y_type: str = "numeric",
    n_series: int = 1,
) -> dict:
    """
    Recommend the best chart type for a given data shape.

    Args:
        data_description: Short description of what the data represents
        x_type: 'category' | 'date' | 'numeric'
        y_type: 'numeric' | 'percent' | 'count'
        n_series: Number of data series to plot

    Returns:
        ChartRecommendationSchema with recommended type and reasoning
    """
    try:
        if x_type == "date":
            rec = "line"
            reason = "Time-series data is best shown as a line chart to highlight trends"
            alts = ["area", "bar"]
        elif x_type == "numeric" and n_series == 2:
            rec = "scatter"
            reason = "Two numeric axes suggest a correlation/scatter plot"
            alts = ["bubble", "heatmap"]
        elif n_series > 3:
            rec = "bar"
            reason = "Multiple series are easier to compare in grouped bars"
            alts = ["line", "stacked_bar"]
        else:
            rec = "bar"
            reason = "Categorical data with numeric values is best shown as a bar chart"
            alts = ["pie", "line"]

        return ChartRecommendationSchema(
            recommended_type=rec,
            reason=reason,
            x_column="x",
            y_column="y",
            alternatives=alts,
        ).model_dump()
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
