# VizForge

**Visualization Intelligence Platform** — 50+ chart types, natural language queries, predictive analytics, auto-storytelling, 13+ data connectors, visual bias detection, and GPU-accelerated rendering. 100% offline, zero API costs.

[![PyPI version](https://badge.fury.io/py/vizforge.svg)](https://pypi.org/project/vizforge/)
[![Build](https://github.com/teyfikoz/vizforge/actions/workflows/publish.yml/badge.svg)](https://github.com/teyfikoz/vizforge/actions/workflows/publish.yml)
[![CI](https://github.com/teyfikoz/VizForge/actions/workflows/ci.yml/badge.svg)](https://github.com/teyfikoz/VizForge/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Installation

```bash
pip install vizforge
```

## Quick Start

```python
import vizforge as vz
import pandas as pd

df = pd.DataFrame({
    "month":   ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "revenue": [120, 145, 132, 178, 195, 210],
    "cost":    [80, 92, 88, 101, 110, 118],
})

# Natural language → chart (no API key)
chart = vz.ask("Show revenue by month", df)
print(type(chart).__name__)  # LineChart
# chart.show()  # opens the interactive Plotly chart

# Forecast next 3 months
fc = vz.forecast(df["revenue"], periods=3)
print(fc.method)  # Moving Average
print(fc.predictions.tolist())  # [172.0, 172.0, 172.0]

# Auto-discover insights
insights = vz.discover_insights(df)
for ins in insights:
    print(ins.description)
```

---

## Features at a Glance

| Feature | Description |
|---------|-------------|
| **50+ Chart Types** | 2D, 3D, geo, network, real-time, statistical |
| **NLQ Engine** | Talk to your data in plain English — no API needed |
| **Predictive Analytics** | Forecast, trend detection, anomaly detection, seasonality |
| **Auto-Storytelling** | Generate narrative reports with evidence-based insights |
| **Visual Bias Detector** | Catch misleading scales, cherry-picking, and chartjunk |
| **Chart Reasoning** | Explainable chart selection with confidence scores |
| **Dashboard Builder** | Multi-chart dashboards with filters, KPI cards, callbacks |
| **13+ Connectors** | PostgreSQL, MySQL, MongoDB, S3, GCS, REST, GraphQL, Excel, Parquet |
| **Video Export** | Animate charts to MP4/WebM/GIF |
| **Plugin System** | Extend with custom chart types, connectors, and renderers |
| **Data Streaming** | Progressive rendering for infinite-size datasets |
| **GPU Rendering** | WebGPU-accelerated charts (1000x faster than Plotly) |
| **🤖 ML Chart Recommender** | GBM recommends optimal chart type from dataset structure — accuracy 85.8%, 8 chart types, lazy-loaded from HuggingFace Hub |

## 🤖 ML Chart Type Recommender (v3.7.0)

GBM classifier trained on 50K samples recommends the best chart type based on your dataset's
structure. Complements the existing rule-based `Chart Reasoning` engine with an ML layer.
Requires `onnxruntime` and `huggingface_hub` (the model is downloaded on first use); without them
`recommend()` falls back to a rule-based answer (`{"recommended": ..., "source": "rule_based"}`).

<!-- readme-test: skip -->
```python
from vizforge.ml_model import ChartRecommenderLoader

loader = ChartRecommenderLoader()

# Time series with single metric
result = loader.recommend(
    n_numeric_cols=1,
    n_categorical_cols=0,
    n_rows=365,
    has_time_series=True,
)
print(result["recommended"])   # line
print(result["alternatives"])  # ['bar', 'area', 'heatmap']

# Geographic data
result = loader.recommend(n_numeric_cols=3, has_geo=True, n_rows=200)
print(result["recommended"])   # map

# High-dimensional numeric data
result = loader.recommend(n_numeric_cols=12, n_categorical_cols=0, n_rows=5000)
print(result["recommended"])   # scatter
```

**Model details:**
- Features: n_numeric_cols, n_categorical_cols, log_n_rows, has_time_series, has_geo, n_unique_cats, has_negative, is_ratio_data
- 8 chart types: bar, line, scatter, pie, heatmap, map, histogram, area
- Algorithm: GradientBoostingClassifier (sklearn → ONNX)
- Accuracy: **85.8%** | 50K synthetic samples
- Model: [`teyfikoz/vizforge-chart-recommender`](https://huggingface.co/teyfikoz/vizforge-chart-recommender)
- Lazy-loaded on first call → cached at `~/.cache/vizforge/`

---

## Natural Language Queries (NLQ)

```python
import vizforge as vz
import pandas as pd

df = pd.DataFrame({
    "month":   ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "revenue": [120, 145, 132, 178, 195, 210],
    "cost":    [80, 92, 88, 101, 110, 118],
})

# Ask questions in plain English — each call returns a VizForge chart object
chart = vz.ask("Show top 3 months by revenue as a bar chart", df)
print(type(chart).__name__)  # BarChart
chart = vz.ask("Compare revenue and cost by month", df)
print(type(chart).__name__)  # LineChart

# NLQ Engine directly
nlq = vz.NLQEngine(df)
result = nlq.ask("Show correlation between revenue and cost")
# result.show()  # call .show() to render the chart
```

---

## Predictive Analytics

```python
import vizforge as vz
import pandas as pd

df = pd.DataFrame({
    "date":  pd.date_range("2024-01-01", periods=365),
    "value": [100 + i * 0.3 + (i % 30) * 5 for i in range(365)],
})

# Forecast next 90 days (ForecastResult: predictions + confidence interval)
fc = vz.forecast(df["value"], periods=90)
print(fc.method)             # Exponential Smoothing
print(len(fc.predictions))   # 90
print(fc.lower_bound.iloc[0] <= fc.predictions.iloc[0] <= fc.upper_bound.iloc[0])  # True

# Use the forecaster directly
from vizforge.predictive.forecaster import ForecastMethod

forecaster = vz.TimeSeriesForecaster(df["value"], method=ForecastMethod.LINEAR)
future = forecaster.forecast(periods=30)
print(future.method)  # Linear Regression

# Trend detection
trend = vz.detect_trend(df["value"])
print(trend.trend_type)    # TrendType.FLAT
print(len(trend.turning_points))  # 24

# Anomaly detection (returns a list of Anomaly objects)
anomalies = vz.detect_anomalies(df["value"], method="zscore", sensitivity=3.0)
print(len(anomalies))  # 0

# Seasonality analysis
season = vz.analyze_seasonality(df["value"])
print(season.period)          # 30
print(season.type)            # SeasonalityType.MONTHLY
```

---

## Auto-Storytelling & Insights

```python
import vizforge as vz
import pandas as pd

df = pd.DataFrame({
    "month":   ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "revenue": [120, 145, 132, 178, 195, 210],
    "cost":    [80, 92, 88, 101, 110, 118],
})

# Discover insights automatically
insights = vz.discover_insights(df)
for ins in insights:
    print(f"[{ins.type.value:12s}] {ins.title}: {ins.description}")
    print(f"  Importance: {ins.importance:.0%}")
# [correlation ] Revenue ↔ Cost: 'revenue' and 'cost' are very strong positively correlated (r = 0.99). ...
#   Importance: 84%

# Generate a narrative story (DataStory: title, summary, narrative, insights, recommendations)
story = vz.generate_story(df, title="Q2 2026 Performance Report")
print(story.title)    # Q2 2026 Performance Report
print(story.summary)  # human-readable narrative with statistics

# Full HTML report (narrative + insights + recommendations)
# vz.generate_report(story, "report.html")
```

---

## Visual Bias Detection

```python
import vizforge as vz

# Detect misleading visualization patterns (uses `df` from the examples above)
detector = vz.VisualBiasDetector()
report: vz.BiasReport = detector.analyze_chart({
    "data":       df["revenue"].values,
    "axis_min":   95,         # truncated y-axis start
    "axis_max":   220,
    "chart_type": "bar",
})
for bias in report.detected_biases:
    print(f"  [{bias['severity'].upper()}] {bias['explanation']}")
    print(f"  Recommendation: {bias['recommendation']}")
print(report.severity)  # high
# [HIGH] Y-axis doesn't start at zero (truncated by 105.6%), exaggerating differences
#   Recommendation: Start y-axis at zero for bar charts
```

---

## Chart Reasoning Engine

```python
import vizforge as vz
import pandas as pd

df = pd.DataFrame({
    "date":    pd.date_range("2024-01-01", periods=365),
    "revenue": [100 + i * 0.3 + (i % 30) * 5 for i in range(365)],
})

engine = vz.ChartReasoningEngine()
decision: vz.ChartDecision = engine.decide(
    df,
    x_col="date", y_col="revenue",
    intent="How has revenue changed over time?"
)
print(decision.recommended)   # line
print(decision.confidence)    # 0.8
print(decision.reasoning[3])  # Recommended: line (confidence: 0.80)
print(decision.alternatives)  # [{'type': 'area', 'score': 0.8}, {'type': 'heatmap', 'score': 0.7}, {'type': 'treemap', 'score': 0.7}]
```

---

## Dashboard Builder

```python
import vizforge as vz

sales = pd.DataFrame({
    "month":   ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
    "revenue": [120, 145, 132, 178, 195, 210],
})

dashboard = vz.create_dashboard(title="Sales Dashboard", rows=2, cols=2, theme="dark")

dashboard.add_kpi("Total Revenue", 1_240_000, row=1, col=1, delta=0.18)
dashboard.add_kpi("Customers", 8_420, row=1, col=2, delta=0.07)
dashboard.add_chart(vz.ask("Show revenue by month", sales), row=2, col=1, title="Revenue Trend")
dashboard.add_text("Analysis: Revenue growth accelerated in Q2.", row=2, col=2)

# dashboard.show()                  # interactive HTML
# dashboard.export("dashboard.html")
```

---

## Data Connectors (13+ Sources)

```python
import vizforge as vz
import pandas as pd

# SQLite (built in, no extra dependencies)
db = vz.connect("sqlite", path=":memory:")
db.write(pd.DataFrame({"month": ["Jan", "Feb"], "revenue": [120, 145]}), table="sales")
df = db.query("SELECT month, revenue FROM sales WHERE revenue > 130")
print(df["month"].tolist())  # ['Feb']

# List available connectors
print(vz.list_connectors())
# {'Databases': ['postgresql', 'mysql', 'sqlite', 'mongodb'], 'Cloud Storage': ['s3', 'gcs', 'azure'],
#  'APIs': ['rest', 'graphql'], 'Files': ['excel', 'parquet', 'hdf5'], 'Web': ['html', 'web']}
```

Remote sources need a reachable server/credentials and the `vizforge[connectors]` extra:

<!-- readme-test: skip -->
```python
import vizforge as vz

# PostgreSQL
conn = vz.connect("postgresql", host="localhost", database="sales", username="admin", password="...")
df = conn.query("SELECT month, revenue FROM sales WHERE year=2026")

# S3 / Parquet
s3 = vz.connect("s3", bucket="my-data", username="AWS_KEY", password="AWS_SECRET")
df = s3.read(key="reports/q2.parquet", file_type="parquet")

# REST API
api = vz.connect("rest", url="https://api.example.com", api_key="...")
df = api.read(endpoint="/metrics", params={"period": "30d"})

# Excel
xl = vz.connect("excel", path="data.xlsx")
df = xl.read(sheet_name="Q2")
```

---

## Video Export (Animated Charts)

Requires `pip install "vizforge[video,export]"` (Pillow + kaleido) and `ffmpeg` on your PATH.

<!-- readme-test: skip -->
```python
import vizforge as vz

chart = vz.ask("Show revenue by month", df)

# Export to video (pass data_frames to animate between data states)
vz.export_video(chart, "revenue.mp4", format="mp4", fps=30)

# GIF for social media
vz.export_video(chart, "preview.gif", format="gif", fps=15, width=800, height=450)
```

---

## Plugin System

```python
import pandas as pd
import plotly.graph_objects as go
import vizforge as vz
from vizforge import ChartPlugin, PluginMetadata

class WaterfallChart(ChartPlugin):
    metadata = PluginMetadata(
        name="waterfall", version="1.0.0", author="me",
        description="Waterfall chart", category="chart", dependencies=[],
    )

    def render(self, data, x, y, **kwargs):
        return go.Figure(go.Waterfall(x=data[x], y=data[y]))

vz.register_plugin(WaterfallChart())  # register an instance
steps = pd.DataFrame({"category": ["Start", "Sales", "Costs"], "change": [100, 40, -25]})
fig = vz.get_plugin("waterfall").render(steps, x="category", y="change")
print([p.name for p in vz.list_plugins()])  # e.g. ['waterfall']
print(type(fig).__name__)  # Figure
```

---

## Data Streaming

<!-- readme-test: skip -->
```python
import sqlalchemy
import vizforge as vz

# Stream from large file without loading into memory
stream = vz.stream_from_file("giant_log.csv", chunk_size=10_000)
chart = vz.StreamingChart("line", stream)
chart.show(x="timestamp", y="value")  # renders progressively as data loads

# Stream from database (any connection pandas.read_sql accepts)
engine = sqlalchemy.create_engine("postgresql://...")
db_stream = vz.stream_from_database(
    engine,
    query="SELECT ts, price FROM ticks ORDER BY ts",
    chunk_size=50_000,
)
```

---

## Themes

```python
import vizforge as vz

# Built-in themes
vz.set_theme("dark")        # dark background
vz.set_theme("minimal")     # clean, white
vz.set_theme("corporate")   # blue/grey business style
vz.set_theme("scientific")  # publication style

# Register custom theme
vz.register_theme(vz.Theme(
    name="mybrand",
    background_color="#0D0D0D",
    primary_color="#FF6B35",
    font_family="Inter, sans-serif",
))
vz.set_theme("mybrand")

print(vz.list_themes()[-1])  # mybrand
vz.set_theme("default")
```

---

## Synthetic Data for Testing

```python
import vizforge as vz

config = vz.SyntheticVizConfig(
    n_points=1000,
    trend=0.05,        # slope per step
    seasonality=2.0,   # seasonal amplitude
    noise=0.1,
    anomaly_rate=0.05,
)
engine = vz.SyntheticVisualizationEngine(config)
df = engine.generate_time_series()
print(df.shape)          # (1000, 3)
print(list(df.columns))  # ['t', 'value', 'is_anomaly']
```

---

## License

MIT — [Teyfik Öz](https://github.com/teyfikoz)
