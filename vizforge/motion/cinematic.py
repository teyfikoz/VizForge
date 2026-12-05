"""
CinematicScene & SceneDirector — Film-quality data storytelling.
Direct your data like a film: establishing shots, zoom into anomalies,
dramatic reveals, Ken Burns effect on charts.

No video library required: pure Plotly animation frames.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dataclasses import dataclass, field
from typing import Literal, Callable


CinematicEffect = Literal[
    "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down",
    "ken_burns", "highlight_anomaly", "dramatic_reveal", "time_lapse",
    "data_wave", "cascade_bars",
]


@dataclass
class Shot:
    """A single cinematic shot: data + camera + timing."""
    name: str
    data: pd.DataFrame | None = None
    effect: CinematicEffect = "zoom_in"
    duration: float = 2.0           # seconds
    title: str = ""
    subtitle: str = ""
    highlight_indices: list[int] = field(default_factory=list)
    camera_start: dict = field(default_factory=lambda: {"x": [0, 1], "y": [0, 1]})
    camera_end: dict = field(default_factory=lambda: {"x": [0, 1], "y": [0, 1]})
    color_accent: str = "#FF6B6B"


class CinematicScene:
    """
    Build a cinematic data story from a sequence of shots.

    Example:
        scene = CinematicScene('Q4 Revenue Story')
        scene.add_shot('opening', df, effect='dramatic_reveal', title='The Numbers That Matter')
        scene.add_shot('zoom', df, effect='zoom_in', highlight_indices=[7, 12])
        scene.add_shot('climax', df, effect='cascade_bars', title='Record Breaking Quarter')
        scene.render(fps=30).export('q4_story.html')
    """

    def __init__(self, title: str = "Data Story", aspect: str = "16:9"):
        self.title = title
        self.aspect = aspect
        self.shots: list[Shot] = []
        self.fig: go.Figure | None = None
        self._frame_registry: list[tuple[str, go.Frame]] = []

    def add_shot(
        self,
        name: str,
        data: pd.DataFrame | None = None,
        effect: CinematicEffect = "zoom_in",
        duration: float = 2.0,
        title: str = "",
        subtitle: str = "",
        highlight_indices: list[int] | None = None,
        color_accent: str = "#FF6B6B",
    ) -> "CinematicScene":
        self.shots.append(Shot(
            name=name, data=data, effect=effect, duration=duration,
            title=title or name, subtitle=subtitle,
            highlight_indices=highlight_indices or [],
            color_accent=color_accent,
        ))
        return self

    def _make_bar_frames(self, shot: Shot, fps: int) -> list[go.Frame]:
        """cascade_bars: bars grow one by one."""
        if shot.data is None:
            return []

        num = shot.data.select_dtypes(include=np.number)
        if num.empty:
            return []

        y_col = num.columns[0]
        y_vals = shot.data[y_col].values.astype(float)
        try:
            x_vals = shot.data.iloc[:, 0].astype(str).tolist()
        except Exception:
            x_vals = [str(i) for i in range(len(y_vals))]

        n_bars = len(y_vals)
        total_frames = max(n_bars, int(shot.duration * fps / 3))
        frames_per_bar = max(1, total_frames // n_bars)
        frames = []

        colors_base = ["#4A5568"] * n_bars
        for step in range(total_frames + 1):
            bars_shown = min(n_bars, step // frames_per_bar + 1)
            partial_y = y_vals[:bars_shown].tolist() + [0] * (n_bars - bars_shown)
            # Last bar partially growing
            if bars_shown < n_bars:
                progress = (step % frames_per_bar) / frames_per_bar
                partial_y[bars_shown - 1] = y_vals[bars_shown - 1] * progress

            frame_colors = [
                shot.color_accent if i < bars_shown else "#2D3748"
                for i in range(n_bars)
            ]
            frames.append(go.Frame(
                data=[go.Bar(
                    x=x_vals, y=partial_y,
                    marker_color=frame_colors,
                    marker_line=dict(width=0),
                )],
                name=f"{shot.name}_{step:04d}",
                layout=go.Layout(
                    title=shot.title + (f"<br><sup>{shot.subtitle}</sup>" if shot.subtitle else ""),
                ),
            ))
        return frames

    def _make_reveal_frames(self, shot: Shot, fps: int) -> list[go.Frame]:
        """dramatic_reveal: data appears with fade-in."""
        if shot.data is None:
            return []

        num = shot.data.select_dtypes(include=np.number)
        if num.empty or len(num.columns) < 1:
            return []

        x_col = shot.data.columns[0]
        y_col = num.columns[0]
        try:
            x = pd.to_numeric(shot.data[x_col], errors="coerce").fillna(range(len(shot.data))).values
        except Exception:
            x = np.arange(len(shot.data))
        y = num[y_col].values.astype(float)

        n_frames = max(20, int(shot.duration * fps / 3))
        frames = []
        for i in range(n_frames + 1):
            reveal_pct = i / n_frames
            n_show = max(1, int(len(x) * reveal_pct))
            opacity = min(1.0, reveal_pct * 1.5)
            frames.append(go.Frame(
                data=[go.Scatter(
                    x=x[:n_show], y=y[:n_show],
                    mode="lines+markers",
                    line=dict(color=shot.color_accent, width=2),
                    marker=dict(size=5, color=shot.color_accent, opacity=opacity),
                    opacity=opacity,
                )],
                name=f"{shot.name}_{i:04d}",
            ))
        return frames

    def _make_highlight_frames(self, shot: Shot, fps: int) -> list[go.Frame]:
        """highlight_anomaly: pulse effect on specific points."""
        if shot.data is None:
            return []

        num = shot.data.select_dtypes(include=np.number)
        if num.empty:
            return []

        x_col = shot.data.columns[0]
        y_col = num.columns[0]
        try:
            x = pd.to_numeric(shot.data[x_col], errors="coerce").values
        except Exception:
            x = np.arange(len(shot.data))
        y = num[y_col].values.astype(float)
        idx = shot.highlight_indices or []
        n_frames = max(20, int(shot.duration * fps / 3))
        frames = []

        for i in range(n_frames):
            pulse = 0.5 + 0.5 * np.sin(i / n_frames * 4 * np.pi)
            sizes = [8 + 24 * pulse if j in idx else 6 for j in range(len(x))]
            colors = [shot.color_accent if j in idx else "#6B9FFF" for j in range(len(x))]
            frames.append(go.Frame(
                data=[go.Scatter(
                    x=x, y=y, mode="markers+lines",
                    marker=dict(size=sizes, color=colors),
                    line=dict(color="#6B9FFF", width=1.5),
                )],
                name=f"{shot.name}_{i:04d}",
            ))
        return frames

    def render(self, fps: int = 24) -> "CinematicScene":
        all_frames = []
        dispatch = {
            "cascade_bars": self._make_bar_frames,
            "dramatic_reveal": self._make_reveal_frames,
            "highlight_anomaly": self._make_highlight_frames,
            "zoom_in": self._make_reveal_frames,
            "zoom_out": self._make_reveal_frames,
            "pan_left": self._make_reveal_frames,
            "data_wave": self._make_reveal_frames,
            "time_lapse": self._make_bar_frames,
            "ken_burns": self._make_reveal_frames,
        }

        for shot in self.shots:
            fn = dispatch.get(shot.effect, self._make_reveal_frames)
            frames = fn(shot, fps)
            all_frames.extend(frames)

        # Initial state
        first_shot = self.shots[0] if self.shots else None
        if first_shot and first_shot.data is not None and len(first_shot.data.columns) > 0:
            num = first_shot.data.select_dtypes(include=np.number)
            x_col = first_shot.data.columns[0]
            y_col = num.columns[0] if not num.empty else first_shot.data.columns[0]
            try:
                x0 = pd.to_numeric(first_shot.data[x_col], errors="coerce").values
            except Exception:
                x0 = np.arange(len(first_shot.data))
            y0 = num[y_col].values.astype(float) if not num.empty else np.zeros(len(first_shot.data))
            initial_data = [go.Scatter(x=x0[:1], y=y0[:1], mode="markers",
                                        marker=dict(size=5, color=first_shot.color_accent))]
        else:
            initial_data = [go.Scatter(x=[0], y=[0], mode="markers")]

        frame_duration = max(16, int(1000 / fps))

        self.fig = go.Figure(
            data=initial_data,
            layout=go.Layout(
                title=dict(text=self.title, font=dict(color="#E8EEFF", size=20)),
                paper_bgcolor="#000814",
                plot_bgcolor="#0A0F1A",
                font=dict(color="#8B9BC8"),
                xaxis=dict(gridcolor="#0F1A2A", zerolinecolor="#1A2744"),
                yaxis=dict(gridcolor="#0F1A2A", zerolinecolor="#1A2744"),
                updatemenus=[{
                    "buttons": [
                        {"args": [None, {"frame": {"duration": frame_duration, "redraw": True},
                                          "fromcurrent": True}],
                         "label": "▶ Play", "method": "animate"},
                        {"args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}],
                         "label": "⏸", "method": "animate"},
                    ],
                    "direction": "left", "type": "buttons",
                    "bgcolor": "#1A2744", "bordercolor": "#2D4A88",
                    "font": dict(color="#8B9BC8"),
                    "x": 0.1, "y": -0.08,
                }],
            ),
            frames=all_frames,
        )
        return self

    def show(self) -> "CinematicScene":
        if self.fig is None:
            self.render()
        self.fig.show()
        return self

    def export(self, filename: str = "cinematic.html") -> str:
        if self.fig is None:
            self.render()
        self.fig.write_html(filename)
        return filename


class SceneDirector:
    """
    Auto-director: analyze data and choose the most dramatic story arc.
    Detects peaks, anomalies, trends → maps to cinematic shots automatically.
    """

    def __init__(self, df: pd.DataFrame, title: str = "Auto Story"):
        self.df = df
        self.title = title

    def auto_direct(self) -> CinematicScene:
        """Analyze data and create a 3-act story automatically."""
        scene = CinematicScene(self.title)
        num = self.df.select_dtypes(include=np.number)
        if num.empty:
            return scene

        y_col = num.columns[0]
        y = num[y_col].values.astype(float)

        # Find anomalies (> 2 sigma)
        mean, std = y.mean(), y.std()
        anomaly_idx = list(np.where(np.abs(y - mean) > 2 * std)[0])

        # Act 1: Establishing shot
        scene.add_shot(
            "Act I — Establishing",
            self.df,
            effect="dramatic_reveal",
            duration=2.5,
            title=f"The {y_col.title()} Story",
            subtitle=f"Range: {y.min():.1f} → {y.max():.1f}",
            color_accent="#6B9FFF",
        )

        # Act 2: Highlight anomalies if any
        if anomaly_idx:
            scene.add_shot(
                "Act II — The Anomalies",
                self.df,
                effect="highlight_anomaly",
                duration=2.0,
                title="Unusual Patterns Detected",
                subtitle=f"{len(anomaly_idx)} data points above 2σ",
                highlight_indices=anomaly_idx,
                color_accent="#FF6B6B",
            )

        # Act 3: Climax — cascade bars
        scene.add_shot(
            "Act III — Climax",
            self.df,
            effect="cascade_bars",
            duration=3.0,
            title=f"{'↑ Growth' if y[-1] > y[0] else '↓ Decline'} — {abs(y[-1]/(y[0] if abs(y[0]) > 1e-9 else 1)-1)*100:.1f}%",
            subtitle="The full picture",
            color_accent="#48BB78" if y[-1] > y[0] else "#FC8181",
        )

        return scene


# Convenience alias
DataCinema = SceneDirector
