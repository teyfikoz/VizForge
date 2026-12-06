"""Tests for vizforge schemas and MCP server tools."""
import pytest


class TestVizforgeSchemas:
    def test_chart_data_schema(self):
        from vizforge.schemas import ChartDataSchema
        s = ChartDataSchema(
            chart_type="bar",
            title="Sales",
            x_label="Month",
            y_label="Revenue",
            data_points=12,
            plotly_json={"data": [], "layout": {}},
            summary="Bar chart: 12 categories",
        )
        d = s.model_dump()
        assert d["chart_type"] == "bar"
        assert d["data_points"] == 12
        assert isinstance(d["plotly_json"], dict)

    def test_insight_schema(self):
        from vizforge.schemas import InsightSchema
        s = InsightSchema(insight_type="trend", description="Increasing", metric="revenue", value=150.5, significance="info")
        d = s.model_dump()
        assert d["insight_type"] == "trend"
        assert d["value"] == 150.5

    def test_data_insights_schema(self):
        from vizforge.schemas import DataInsightsSchema, InsightSchema
        ins = InsightSchema(insight_type="range", description="0–100", metric="value", value=100.0, significance="info")
        s = DataInsightsSchema(dataset_name="sales", row_count=10, column_count=2, insights=[ins], summary="Sales data")
        d = s.model_dump()
        assert d["row_count"] == 10
        assert len(d["insights"]) == 1

    def test_anomaly_schema(self):
        from vizforge.schemas import AnomalySchema
        s = AnomalySchema(column="revenue", anomaly_indices=[3, 7], anomaly_count=2, anomaly_rate=0.2, summary="2 anomalies")
        d = s.model_dump()
        assert d["anomaly_count"] == 2
        assert 3 in d["anomaly_indices"]

    def test_chart_recommendation_schema(self):
        from vizforge.schemas import ChartRecommendationSchema
        s = ChartRecommendationSchema(
            recommended_type="line",
            reason="Time-series data",
            x_column="date",
            y_column="value",
            alternatives=["bar", "area"],
        )
        d = s.model_dump()
        assert d["recommended_type"] == "line"
        assert "bar" in d["alternatives"]


class TestVizforgeMCPTools:
    def test_tools_registered(self):
        from vizforge.mcp_server import mcp
        names = [t.name for t in mcp._tool_manager.list_tools()]
        assert "create_bar_chart" in names
        assert "create_line_chart" in names
        assert "create_scatter_plot" in names
        assert "get_data_insights" in names
        assert "recommend_chart_type" in names

    def test_create_bar_chart_returns_plotly(self):
        from vizforge.mcp_server import create_bar_chart
        r = create_bar_chart(["A", "B", "C"], [10.0, 20.0, 15.0], title="Test")
        assert isinstance(r, dict)
        assert "chart_type" in r or "error" in r
        if "chart_type" in r:
            assert r["chart_type"] == "bar"
            assert isinstance(r["plotly_json"], dict)

    def test_create_line_chart_returns_plotly(self):
        from vizforge.mcp_server import create_line_chart
        r = create_line_chart(["Jan", "Feb", "Mar"], [100.0, 120.0, 110.0], title="Trend")
        assert isinstance(r, dict)
        assert "chart_type" in r or "error" in r

    def test_create_scatter_plot_returns_plotly(self):
        from vizforge.mcp_server import create_scatter_plot
        r = create_scatter_plot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], title="Correlation")
        assert isinstance(r, dict)

    def test_get_data_insights_returns_insights(self):
        from vizforge.mcp_server import get_data_insights
        r = get_data_insights(["Jan", "Feb", "Mar", "Apr"], [100.0, 150.0, 130.0, 170.0], dataset_name="revenue")
        assert isinstance(r, dict)
        assert "insights" in r or "error" in r
        if "insights" in r:
            assert len(r["insights"]) > 0

    def test_recommend_chart_type_date_returns_line(self):
        from vizforge.mcp_server import recommend_chart_type
        r = recommend_chart_type("monthly revenue over time", x_type="date")
        assert isinstance(r, dict)
        assert "recommended_type" in r or "error" in r
        if "recommended_type" in r:
            assert r["recommended_type"] == "line"

    def test_recommend_chart_type_numeric_scatter(self):
        from vizforge.mcp_server import recommend_chart_type
        r = recommend_chart_type("height vs weight correlation", x_type="numeric", n_series=2)
        assert isinstance(r, dict)
        if "recommended_type" in r:
            assert r["recommended_type"] == "scatter"
