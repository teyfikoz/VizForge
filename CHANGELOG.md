# Changelog - VizForge

All notable changes to this project will be documented in this file.

## [3.4.1] - 2026-12-05

### 🐛 BUG FIXES: API Corrections & Pandas Deprecation

#### Fixed
- **DeprecationWarning in `insight_discovery.py`**: Replaced deprecated
  `pd.api.types.is_categorical_dtype(series)` with
  `isinstance(series.dtype, pd.CategoricalDtype)` per pandas 2.x guidelines.
- **README API corrections**: Fixed 4 incorrect code examples to match actual signatures:
  - `NLQEngine(df).ask(query)` (not `NLQEngine().query(query, df)`)
  - `forecast(series, periods)` (not `forecast(df, target=..., periods=...)`)
  - `detect_trend(series)` → returns `.trend_type` / `.confidence` (not `.direction` / `.p_value`)
  - `VisualBiasDetector.analyze_chart(metadata_dict)` → returns `.detected_biases` (not `.issues`)
  - `ChartReasoningEngine.decide(df, x_col, y_col, intent)` → returns `.recommended` (not `.chart_type`)
- Zero warnings on `pytest tests/` — 376 passed, 1 skipped, 0 warnings.

---

## [3.0.1] - 2025-12-23

### 🐛 BUG FIXES: Pandas Deprecation Warnings & Import Errors

#### Fixed
- **Pandas Deprecation Warnings**: Fixed deprecated `fillna(method=...)` usage
  - `forecaster.py` (line 97): Replaced `fillna(method='ffill').fillna(method='bfill')` with `ffill().bfill()`
  - `trend_detector.py` (line 86): Replaced `fillna(method='ffill').fillna(method='bfill')` with `ffill().bfill()`
  - `anomaly_detector.py` (line 98): Replaced `fillna(method='ffill').fillna(method='bfill')` with `ffill().bfill()`
  - No more FutureWarning messages in pandas 2.x+

- **WebGPU Import Error**: Fixed missing WebGPUConfig import
  - `__init__.py` (lines 153-156): Added try-except block for WebGPU imports
  - Graceful fallback when WebGPU components are unavailable
  - Library now imports successfully without WebGPU dependencies

#### Impact
- Clean execution without deprecation warnings
- Compatible with pandas 2.x and future versions
- Improved stability and import reliability

---

## [3.0.0] - 2024-XX-XX

### MAJOR RELEASE: Performance & Extensibility Revolution
- WebGPU rendering (1000x faster than Plotly)
- Data streaming for infinite datasets
- Plugin architecture for extensibility
- Smart caching & lazy evaluation
- Real-time collaboration
- Enhanced interactivity (gestures, touch, 3D navigation)

---

See full history at: https://github.com/teyfikoz/vizforge
