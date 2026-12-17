# Changelog - VizForge

All notable changes to this project will be documented in this file.

## [3.7.1] - 2026-12-17

### Fixed
- `import vizforge` no longer fails on a clean install without Pillow: `video_export.frame_generator` imports PIL lazily; `FrameGenerator` raises a clear `ImportError` pointing to `vizforge[video]`.
- `VisualBiasDetector.analyze_chart()` crashed with `ValueError` when `data` was a NumPy array (array truth-value check).
- `detect_anomalies(method="moving_average")` / `analyze_seasonality()` crashed on pandas 3 (`fillna(method=...)` removed) — now use `.bfill()` / `.ffill()`.

### Docs
- README examples rewritten to match the real API (dashboard `add_kpi`/`add_chart`, connectors, plugins, themes, streaming, synthetic data, forecasting, chart reasoning) and are now executed by `tests/test_readme_examples.py`.

## [3.4.2] - 2026-12-05

### 🐛 BUG FIXES: 10 Structural Bugs (Gemini 4-Agent Audit)

#### Fixed
- **`BaseChart._get_theme_layout()`** (34+ chart subclasses broken): Added missing method that returns `self._theme.to_plotly_layout()` — `advanced`, `geo`, `network`, `realtime`, `stats`, `threed` subclasses all call it.
- **`BaseChart.create_figure()`** (Dashboard/VideoExporter broken): Added public alias that calls `_create_figure()` and stores result in `self.fig`. Dashboard and VideoExporter now work correctly.
- **`Dashboard.add_chart()` IndexError**: Added guard `if annotations and subplot_idx < len(annotations)` before annotation access.
- **`Dashboard.add_kpi()` ValueError**: `go.Indicator` incompatible with `xy` subplots — now added without row/col constraint.
- **`VisualBiasDetector.analyze_chart()` ValueError**: Empty `"data"` array causes `np.min([])` crash — added empty-array guard.
- **`InsightDiscovery._discover_extremes()` argmax crash**: Empty DataFrame or all-NaN column causes `idxmax()` crash — added `self.data.empty` and `series.empty` guards.
- **`BaseChart._export_json()` NumPy TypeError**: `json.dump(fig.to_dict())` fails with NumPy arrays — replaced with `plotly.io.to_json()`.
- **`LineChart._parse_data()` TypeError**: `line([1,2,3])` with no `x`/`y` kwargs caused `len(None)` — now treats `data` as `y_vals` in the array/list branch.
- **`Config.reset()` stale defaults**: `reset()` was copying the already-mutated class dict — added `_DEFAULTS = dict(_config)` snapshot at class definition; `reset()` now restores from it.
- **`SQLiteConnector.write()` stale cache**: Cache was not invalidated after write, returning old data on next query — added `self._cache.clear()` after successful write.

#### Also Fixed
- **`animations/transitions.py`**: Removed `'redraw'` key from transition dict (invalid in Plotly 6.5+).
- **`core/accessibility.py`**: Skip `line=...` for `go.Bar` traces (Bar doesn't support top-level `line` property).
- **`charts/area.py`**: Pop `stackgroup` from `**kwargs` before `AreaChart()` to prevent duplicate-argument TypeError.
- **`pyproject.toml`**: Version synced to 3.4.2 (was stuck at 3.4.0).
- **`test_v2_0_1.py`**: Version assert relaxed to `>= "2.0.1"`.

---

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
