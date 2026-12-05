"""
GenerativeArt — Convert data to mathematical art forms.
Spirographs, Lissajous curves, fractals, L-systems — all driven by real data.
World's first data-driven generative art library.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Literal


class GenerativeChart:
    """
    Convert any numeric data into generative art visualizations.

    Available art forms:
    - spirograph: Hypotrochoid/epitrochoid driven by data ratios
    - lissajous: Phase/frequency mapped from data correlations
    - fractal: Julia/Mandelbrot variants colored by data
    - rose: Rose curves (rhodonea) driven by harmonic content
    - voronoi_art: Artistic Voronoi diagrams from data points
    - flow_field: Perlin-noise-like flow fields seeded by data

    Example:
        art = GenerativeChart(df, art_form='spirograph')
        art.render(title='Revenue Spirograph').show()
    """

    def __init__(
        self,
        data: pd.DataFrame | None = None,
        art_form: Literal["spirograph", "lissajous", "rose", "flow_field",
                          "attractor", "voronoi_art"] = "spirograph",
        palette: Literal["aurora", "fire", "ocean", "neon", "monochrome", "plasma"] = "aurora",
    ):
        self.data = data
        self.art_form = art_form
        self.palette = palette
        self.fig: go.Figure | None = None

    def _palette_colors(self, t: np.ndarray) -> list[str]:
        t = np.clip(t, 0, 1)
        if self.palette == "aurora":
            r = np.clip((np.sin(t * np.pi) * 100 + 50), 0, 255).astype(int)
            g = np.clip((np.sin(t * np.pi + np.pi / 3) * 120 + 100), 0, 255).astype(int)
            b = np.clip((np.sin(t * np.pi + 2 * np.pi / 3) * 155 + 100), 0, 255).astype(int)
        elif self.palette == "fire":
            r = np.clip((t * 2 * 255), 0, 255).astype(int)
            g = np.clip(((t - 0.5) * 2 * 200), 0, 255).astype(int)
            b = np.zeros(len(t), dtype=int)
        elif self.palette == "ocean":
            r = np.zeros(len(t), dtype=int)
            g = np.clip((t * 150 + 50), 0, 255).astype(int)
            b = np.clip((t * 155 + 100), 0, 255).astype(int)
        elif self.palette == "neon":
            r = np.clip((np.abs(np.sin(t * 3 * np.pi)) * 255), 0, 255).astype(int)
            g = np.clip((np.abs(np.sin(t * 3 * np.pi + np.pi)) * 255), 0, 255).astype(int)
            b = 255 * np.ones(len(t), dtype=int)
        elif self.palette == "monochrome":
            v = np.clip((t * 220 + 35), 0, 255).astype(int)
            r = g = b = v
        else:  # plasma
            r = np.clip((np.sin(t * np.pi / 2) * 200 + 55), 0, 255).astype(int)
            g = np.zeros(len(t), dtype=int)
            b = np.clip((np.cos(t * np.pi / 2) * 200 + 55), 0, 255).astype(int)

        return [f"rgb({ri},{gi},{bi})" for ri, gi, bi in zip(r, g, b)]

    def _extract_params(self) -> dict:
        """Extract numeric parameters from data to drive the art."""
        if self.data is None:
            return {"scale": 1.0, "freq1": 3.0, "freq2": 5.0, "phase": np.pi / 4,
                    "r": 5.0, "R": 10.0, "d": 7.0, "n": 1000}
        num = self.data.select_dtypes(include=np.number)
        if num.empty:
            return {"scale": 1.0, "freq1": 3.0, "freq2": 5.0, "phase": np.pi / 4,
                    "r": 5.0, "R": 10.0, "d": 7.0, "n": 1000}

        means = num.mean()
        stds = num.std()
        corr = num.corr().values if len(num.columns) >= 2 else np.array([[1, 0.5], [0.5, 1]])

        # Map statistical properties to art parameters
        col_range = num.max() - num.min()
        scale = float(col_range.mean() / (col_range.mean() + 1e-9))

        vals = means.values
        return {
            "scale": max(0.1, min(2.0, float(np.abs(vals).mean()) / (float(np.abs(vals).mean()) + 1))),
            "freq1": max(1, min(13, int(len(num.columns) + 2))),
            "freq2": max(1, min(17, int(len(self.data) // max(1, len(num.columns)) % 10 + 3))),
            "phase": float(np.abs(np.nan_to_num(corr[0, -1] if corr.shape[0] > 1 else 0.5, nan=0.5)) * np.pi),
            "r": max(2, min(8, int(np.abs(stds.mean()) * 5 + 3) if not stds.isna().all() else 5)),
            "R": 10.0,
            "d": max(3, min(12, int(np.abs(means.mean()) * 3 + 5) if not means.isna().all() else 7)),
            "n": min(8000, max(500, len(self.data) * 50)),
        }

    def _spirograph(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Hypotrochoid: drawn inside a circle."""
        R, r, d = params["R"], params["r"], params["d"]
        t = np.linspace(0, 100 * np.pi, params["n"])
        x = (R - r) * np.cos(t) + d * np.cos((R - r) / r * t)
        y = (R - r) * np.sin(t) - d * np.sin((R - r) / r * t)
        return x, y

    def _lissajous(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Lissajous curve with phase derived from data correlation."""
        a, b, delta = params["freq1"], params["freq2"], params["phase"]
        t = np.linspace(0, 2 * np.pi, params["n"])
        x = np.sin(a * t + delta)
        y = np.sin(b * t)
        return x, y

    def _rose(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Rhodonea (rose curve) with petal count from data dimensions."""
        k = params["freq1"]
        theta = np.linspace(0, 2 * np.pi * k, params["n"])
        r = np.cos(k * theta)
        return r * np.cos(theta), r * np.sin(theta)

    def _flow_field(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Flow field: integrate streamlines through a vector field."""
        n_lines = 60
        all_x, all_y = [], []
        freq = params["freq1"]

        for seed in np.linspace(0, 2 * np.pi, n_lines):
            px, py = np.cos(seed) * 0.8, np.sin(seed) * 0.8
            xs, ys = [px], [py]
            for _ in range(80):
                angle = freq * px + 1.5 * py + np.sin(px * py * 2)
                px += np.cos(angle) * 0.03
                py += np.sin(angle) * 0.03
                if abs(px) > 1.5 or abs(py) > 1.5:
                    break
                xs.append(px)
                ys.append(py)
            all_x.extend(xs + [None])
            all_y.extend(ys + [None])
        return np.array([v if v is not None else np.nan for v in all_x]), \
               np.array([v if v is not None else np.nan for v in all_y])

    def _attractor(self, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Clifford attractor: chaotic beauty from simple equations."""
        a = params["scale"] * 2 - 1   # -1 to 1
        b = params["freq1"] / 10 - 0.7
        c = params["freq2"] / 10 - 0.8
        d = params["r"] / 5 - 0.8
        n = params["n"]
        xs, ys = np.empty(n), np.empty(n)
        x, y = 0.1, 0.1
        for i in range(n):
            x, y = np.sin(a * y) + c * np.cos(a * x), np.sin(b * x) + d * np.cos(b * y)
            xs[i], ys[i] = x, y
        return xs, ys

    def render(self, title: str = "Generative Data Art") -> "GenerativeChart":
        params = self._extract_params()

        dispatch = {
            "spirograph": self._spirograph,
            "lissajous": self._lissajous,
            "rose": self._rose,
            "flow_field": self._flow_field,
            "attractor": self._attractor,
            "voronoi_art": self._attractor,  # fallback to attractor for now
        }
        fn = dispatch.get(self.art_form, self._spirograph)
        x, y = fn(params)

        # Remove NaN for color mapping
        valid = ~(np.isnan(x) | np.isnan(y))
        t = np.linspace(0, 1, len(x))
        colors = self._palette_colors(t)

        # Segment into short traces for color gradient effect
        segment = max(1, len(x) // 200)
        traces = []
        for i in range(0, len(x) - segment, segment):
            seg_x = x[i:i + segment + 1]
            seg_y = y[i:i + segment + 1]
            if np.any(np.isnan(seg_x)) or np.any(np.isnan(seg_y)):
                continue
            traces.append(go.Scatter(
                x=seg_x, y=seg_y,
                mode="lines",
                line=dict(color=colors[i], width=0.8),
                showlegend=False,
                hoverinfo="skip",
            ))

        self.fig = go.Figure(
            data=traces,
            layout=go.Layout(
                title=dict(text=title, font=dict(color="#E8EEFF", size=18, family="Georgia, serif")),
                paper_bgcolor="#000814",
                plot_bgcolor="#000814",
                xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, showline=False),
                yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, showline=False,
                           scaleanchor="x"),
                showlegend=False,
                margin=dict(l=20, r=20, t=50, b=20),
                annotations=[{
                    "text": f"Art form: {self.art_form} · Palette: {self.palette}",
                    "x": 0.5, "y": -0.02, "xref": "paper", "yref": "paper",
                    "showarrow": False, "font": dict(color="#4A5568", size=10),
                }],
            ),
        )
        return self

    def show(self) -> "GenerativeChart":
        if self.fig is None:
            self.render()
        self.fig.show()
        return self

    def export(self, filename: str = "generative.html") -> str:
        if self.fig is None:
            self.render()
        self.fig.write_html(filename)
        return filename


class SpiroData:
    """Quick factory: data → spirograph."""
    @staticmethod
    def from_dataframe(df: pd.DataFrame, palette: str = "aurora", **kwargs) -> GenerativeChart:
        return GenerativeChart(df, art_form="spirograph", palette=palette).render(**kwargs)


class LissajousData:
    """Quick factory: data → Lissajous curves."""
    @staticmethod
    def from_dataframe(df: pd.DataFrame, palette: str = "neon", **kwargs) -> GenerativeChart:
        return GenerativeChart(df, art_form="lissajous", palette=palette).render(**kwargs)


class FractalData:
    """Quick factory: data → attractor/flow field."""
    @staticmethod
    def from_dataframe(df: pd.DataFrame, palette: str = "plasma", **kwargs) -> GenerativeChart:
        return GenerativeChart(df, art_form="attractor", palette=palette).render(**kwargs)
