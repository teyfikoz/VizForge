"""Regression tests for import/runtime bugs fixed in 3.7.1."""
import subprocess
import sys

import numpy as np
import pandas as pd

import vizforge as vz


def test_import_does_not_require_pillow():
    code = (
        "import sys; sys.modules['PIL'] = None\n"
        "import vizforge\n"
        "from vizforge.video_export import FrameGenerator\n"
        "try:\n"
        "    FrameGenerator(chart=None)\n"
        "except ImportError as e:\n"
        "    assert 'Pillow' in str(e)\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_bias_detector_accepts_numpy_array():
    report = vz.VisualBiasDetector().analyze_chart(
        {"data": np.array([120, 145, 132, 178]), "axis_min": 95, "axis_max": 220, "chart_type": "bar"}
    )
    assert report.severity == "high"
    assert report.detected_biases[0]["type"] == "axis_truncation"


def test_moving_average_anomalies_and_seasonality_run_on_current_pandas():
    values = pd.Series([100 + (i % 30) * 5 for i in range(120)], dtype=float)
    values.iloc[60] = 1000.0
    anomalies = vz.detect_anomalies(values, method="moving_average")
    assert any(a.index == 60 for a in anomalies)
    clean = pd.Series([100 + i * 0.3 + (i % 30) * 5 for i in range(365)])
    assert vz.analyze_seasonality(clean).period == 30
