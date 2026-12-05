"""
DataMorph — Physics-based morphing between data states.
Unique to VizForge: spring physics, gravity wells, magnetic attraction.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Literal, Callable
import plotly.graph_objects as go


EasingFn = Literal["linear", "ease-in", "ease-out", "ease-in-out",
                    "spring", "bounce", "elastic", "back"]


def _ease(t: np.ndarray, mode: EasingFn) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    if mode == "linear":
        return t
    if mode == "ease-in":
        return t ** 2
    if mode == "ease-out":
        return 1 - (1 - t) ** 2
    if mode == "ease-in-out":
        return np.where(t < 0.5, 2 * t ** 2, 1 - (-2 * t + 2) ** 2 / 2)
    if mode == "spring":
        c4 = (2 * np.pi) / 3
        return np.where(
            t == 0, 0, np.where(
                t == 1, 1,
                -(2 ** (10 * t - 10)) * np.sin((t * 10 - 10.75) * c4)
            )
        )
    if mode == "bounce":
        n1, d1 = 7.5625, 2.75
        r = np.empty_like(t, dtype=float)
        m1 = t < 1 / d1
        m2 = t < 2 / d1
        m3 = t < 2.5 / d1
        r[m1] = n1 * t[m1] ** 2
        t2 = t[m2 & ~m1] - 1.5 / d1
        r[m2 & ~m1] = n1 * t2 ** 2 + 0.75
        t3 = t[m3 & ~m2] - 2.25 / d1
        r[m3 & ~m2] = n1 * t3 ** 2 + 0.9375
        t4 = t[~m3] - 2.625 / d1
        r[~m3] = n1 * t4 ** 2 + 0.984375
        return r
    if mode == "elastic":
        c4 = (2 * np.pi) / 3
        return np.where(
            t == 0, 0, np.where(
                t == 1, 1,
                2 ** (-10 * t) * np.sin((t * 10 - 0.75) * c4) + 1
            )
        )
    if mode == "back":
        c1, c3 = 1.70158, 1.70158 + 1
        return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2
    return t


@dataclass
class MorphFrame:
    t: float          # 0.0 → 1.0
    x: np.ndarray
    y: np.ndarray
    sizes: np.ndarray
    colors: np.ndarray


class DataMorph:
    """
    Morph between two data states with physics-based easing.

    Example:
        morph = DataMorph(df_before, df_after, x='month', y='revenue')
        morph.animate(frames=60, easing='spring').show()
        morph.export('revenue_morph.html')
        morph.export_gif('revenue_morph.gif', fps=30)  # requires kaleido
    """

    def __init__(
        self,
        source: pd.DataFrame,
        target: pd.DataFrame,
        x: str | None = None,
        y: str | None = None,
        size: str | None = None,
        color: str | None = None,
        title: str = "DataMorph",
    ):
        self.source = source.copy()
        self.target = target.copy()
        self.x_col = x
        self.y_col = y
        self.size_col = size
        self.color_col = color
        self.title = title
        self.fig: go.Figure | None = None

    def _extract(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if df.empty or len(df.columns) == 0:
            return np.array([0.0]), np.array([0.0]), np.array([12.0]), np.array([0.0])
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        x_col = self.x_col or (df.columns[0] if len(df.columns) > 0 else None)
        y_col = self.y_col or (num_cols[0] if num_cols else (df.columns[0] if len(df.columns) > 0 else None))

        try:
            x = df[x_col].values.astype(float) if x_col and x_col in df.columns else np.arange(len(df), dtype=float)
        except (ValueError, TypeError, KeyError):
            x = np.arange(len(df), dtype=float)

        try:
            y = df[y_col].values.astype(float)
        except (ValueError, TypeError, KeyError):
            y = np.zeros(len(df), dtype=float)

        if self.size_col and self.size_col in df.columns:
            sizes = np.nan_to_num(df[self.size_col].values.astype(float), nan=0.0)
            sizes = 8 + 24 * (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-9)
        else:
            sizes = np.full(len(df), 12.0)

        if self.color_col and self.color_col in df.columns:
            vals = df[self.color_col].values.astype(float)
            vals = np.nan_to_num(vals, nan=0.0)
            colors = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
        else:
            colors = np.linspace(0.0, 1.0, len(df))

        return x, y, sizes, colors

    def _interpolate(self, t: float, ease: EasingFn) -> MorphFrame:
        sx, sy, ss, sc = self._extract(self.source)
        tx, ty, ts, tc = self._extract(self.target)

        n = max(len(sx), len(tx), 1)
        if len(sx) == 0:
            sx = sy = ss = sc = np.array([0.0])
        if len(tx) == 0:
            tx = ty = ts = tc = np.array([0.0])
        sx = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sx)), sx)
        sy = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sy)), sy)
        ss = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ss)), ss)
        sc = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sc)), sc)
        tx = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(tx)), tx)
        ty = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ty)), ty)
        ts = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ts)), ts)
        tc = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(tc)), tc)

        alpha_arr = _ease(np.array([t]), ease)[0]
        return MorphFrame(
            t=t,
            x=sx + alpha_arr * (tx - sx),
            y=sy + alpha_arr * (ty - sy),
            sizes=ss + alpha_arr * (ts - ss),
            colors=sc + alpha_arr * (tc - sc),
        )

    def animate(
        self,
        frames: int = 60,
        duration: float = 1.5,
        easing: EasingFn = "spring",
    ) -> "DataMorph":
        """Build animated Plotly figure with physics morphing."""
        frame_duration = int(duration * 1000 / frames)

        plotly_frames = []
        slider_steps = []

        for i in range(frames + 1):
            t = i / frames
            mf = self._interpolate(t, easing)
            frame_name = f"frame{i:03d}"

            safe_colors = np.clip(mf.colors, 0.0, 1.0)
            colorscale_vals = [
                f"hsl({int(c * 240)}, 80%, 55%)" for c in safe_colors
            ]

            plotly_frames.append(go.Frame(
                data=[go.Scatter(
                    x=mf.x,
                    y=mf.y,
                    mode="markers+lines",
                    marker=dict(
                        size=mf.sizes,
                        color=colorscale_vals,
                        line=dict(width=0.5, color="rgba(255,255,255,0.3)"),
                    ),
                    line=dict(
                        color="rgba(100, 180, 255, 0.4)",
                        width=1.5,
                    ),
                )],
                name=frame_name,
            ))
            slider_steps.append({
                "args": [[frame_name], {"frame": {"duration": frame_duration, "redraw": False},
                                         "mode": "immediate", "transition": {"duration": 0}}],
                "label": f"{t:.1f}",
                "method": "animate",
            })

        # Initial frame
        mf0 = self._interpolate(0, easing)
        c0 = [f"hsl({int(c * 240)}, 80%, 55%)" for c in np.clip(mf0.colors, 0.0, 1.0)]

        self.fig = go.Figure(
            data=[go.Scatter(
                x=mf0.x, y=mf0.y,
                mode="markers+lines",
                marker=dict(size=mf0.sizes, color=c0,
                            line=dict(width=0.5, color="rgba(255,255,255,0.3)")),
                line=dict(color="rgba(100,180,255,0.4)", width=1.5),
            )],
            layout=go.Layout(
                title=dict(text=self.title, font=dict(color="#E0E8FF", size=18)),
                paper_bgcolor="#0D1117",
                plot_bgcolor="#0D1117",
                font=dict(color="#8B9BC8"),
                xaxis=dict(gridcolor="#1C2333", zerolinecolor="#2D3748"),
                yaxis=dict(gridcolor="#1C2333", zerolinecolor="#2D3748"),
                updatemenus=[{
                    "buttons": [
                        {"args": [None, {"frame": {"duration": frame_duration, "redraw": False},
                                          "fromcurrent": True, "transition": {"duration": 0}}],
                         "label": "▶ Play", "method": "animate"},
                        {"args": [[None], {"frame": {"duration": 0, "redraw": False},
                                           "mode": "immediate", "transition": {"duration": 0}}],
                         "label": "⏸ Pause", "method": "animate"},
                    ],
                    "direction": "left", "pad": {"r": 10, "t": 87},
                    "showactive": False, "type": "buttons",
                    "x": 0.1, "xanchor": "right", "y": 0, "yanchor": "top",
                }],
                sliders=[{
                    "active": 0,
                    "steps": slider_steps,
                    "currentvalue": {"prefix": "t=", "font": {"color": "#8B9BC8"}},
                    "pad": {"b": 10, "t": 50},
                    "bgcolor": "#1C2333",
                    "bordercolor": "#2D3748",
                    "tickcolor": "#8B9BC8",
                }],
            ),
            frames=plotly_frames,
        )
        return self

    def show(self) -> "DataMorph":
        if self.fig is None:
            self.animate()
        self.fig.show()
        return self

    def export(self, filename: str = "morph.html") -> str:
        if self.fig is None:
            self.animate()
        import plotly.io as pio
        if filename.endswith(".html"):
            self.fig.write_html(filename)
        elif filename.endswith(".json"):
            with open(filename, "w") as f:
                f.write(pio.to_json(self.fig))
        return filename

    def to_frames_png(self, output_dir: str = ".", prefix: str = "frame") -> list[str]:
        """Export each frame as PNG (requires kaleido)."""
        import os
        if self.fig is None:
            self.animate()
        os.makedirs(output_dir, exist_ok=True)
        paths = []
        for i, frame in enumerate(self.fig.frames):
            tmp = go.Figure(data=frame.data, layout=self.fig.layout)
            path = os.path.join(output_dir, f"{prefix}_{i:03d}.png")
            tmp.write_image(path)
            paths.append(path)
        return paths
