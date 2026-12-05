"""
ParticleField — Data as animated particle systems.
Unique: each data point becomes a living particle with velocity,
mass, and attraction/repulsion forces.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Literal


ParticleMode = Literal["drift", "orbit", "swarm", "explosion", "galaxy", "wave"]


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "mass", "value", "color_hue")

    def __init__(self, x: float, y: float, value: float = 1.0, hue: float = 180.0):
        self.x = x
        self.y = y
        self.vx = np.random.normal(0, 0.02)
        self.vy = np.random.normal(0, 0.02)
        self.mass = max(0.1, value)
        self.value = value
        self.color_hue = hue


class ParticleField:
    """
    Visualize data as an animated particle field.

    Each data point is a particle with physics properties:
    - mass = data value (larger values = bigger/heavier particles)
    - color = mapped from data dimension
    - velocity = influenced by neighbors (swarm intelligence)

    Example:
        field = ParticleField(df, x='gdp', y='happiness', size='population',
                              mode='swarm', title='World Happiness Particles')
        field.simulate(steps=120).show()
        field.export('world_particles.html')
    """

    def __init__(
        self,
        data: pd.DataFrame,
        x: str | None = None,
        y: str | None = None,
        size: str | None = None,
        color: str | None = None,
        mode: ParticleMode = "swarm",
        title: str = "Particle Field",
        theme: Literal["dark", "neon", "cosmic", "matrix"] = "cosmic",
    ):
        self.df = data.copy()
        self.x_col = x
        self.y_col = y
        self.size_col = size
        self.color_col = color
        self.mode = mode
        self.title = title
        self.theme = theme
        self.fig: go.Figure | None = None
        self._particles: list[Particle] = []
        self._init_particles()

    def _init_particles(self) -> None:
        if self.df.empty:
            self._particles = []
            return
        num_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        all_cols = self.df.columns.tolist()
        x_col = self.x_col or (num_cols[0] if num_cols else all_cols[0] if all_cols else None)
        y_col = self.y_col or (num_cols[1] if len(num_cols) > 1 else num_cols[0] if num_cols else all_cols[0] if all_cols else None)
        if x_col is None or y_col is None:
            self._particles = []
            return

        try:
            xs = self.df[x_col].values.astype(float)
            xs = (xs - xs.min()) / (xs.max() - xs.min() + 1e-9)
        except Exception:
            xs = np.linspace(0, 1, len(self.df))

        try:
            ys = self.df[y_col].values.astype(float)
            ys = (ys - ys.min()) / (ys.max() - ys.min() + 1e-9)
        except Exception:
            ys = np.linspace(0, 1, len(self.df))

        if self.size_col and self.size_col in self.df.columns:
            vals = self.df[self.size_col].values.astype(float)
            vals = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9) + 0.1
        else:
            vals = np.ones(len(self.df))

        hues = np.linspace(180, 360, len(self.df))

        self._particles = [
            Particle(x, y, v, h)
            for x, y, v, h in zip(xs, ys, vals, hues)
        ]

    def _step(self, dt: float = 0.016) -> None:
        n = len(self._particles)
        positions = np.array([[p.x, p.y] for p in self._particles])
        velocities = np.array([[p.vx, p.vy] for p in self._particles])
        masses = np.array([p.mass for p in self._particles])

        if self.mode == "swarm":
            # Boids-inspired: separation, alignment, cohesion
            center = positions.mean(axis=0)
            for i, p in enumerate(self._particles):
                diffs = positions - np.array([p.x, p.y])
                dists = np.linalg.norm(diffs, axis=1) + 1e-6
                dists[i] = 1e9

                # Separation
                close = dists < 0.08
                sep = -diffs[close].sum(axis=0) * 0.01

                # Cohesion
                coh = (center - np.array([p.x, p.y])) * 0.001

                # Noise
                noise = np.random.normal(0, 0.002, 2)

                # Apply
                p.vx += (sep[0] + coh[0] + noise[0])
                p.vy += (sep[1] + coh[1] + noise[1])
                speed = np.sqrt(p.vx**2 + p.vy**2)
                if speed > 0.03:
                    p.vx = p.vx / speed * 0.03
                    p.vy = p.vy / speed * 0.03

        elif self.mode == "orbit":
            cx, cy = 0.5, 0.5
            for p in self._particles:
                dx, dy = cx - p.x, cy - p.y
                dist = np.sqrt(dx**2 + dy**2) + 1e-6
                # Circular force
                p.vx += (-dy / dist) * 0.002 + dx * 0.0001 * np.random.randn()
                p.vy += (dx / dist) * 0.002 + dy * 0.0001 * np.random.randn()

        elif self.mode == "wave":
            t_global = getattr(self, "_t_global", 0)
            self._t_global = t_global + dt
            for i, p in enumerate(self._particles):
                target_y = 0.5 + 0.3 * np.sin(p.x * 4 * np.pi + t_global * 2)
                p.vy += (target_y - p.y) * 0.05
                p.vx += (i / n - p.x) * 0.01

        elif self.mode == "galaxy":
            cx, cy = 0.5, 0.5
            for i, p in enumerate(self._particles):
                dx, dy = p.x - cx, p.y - cy
                dist = np.sqrt(dx**2 + dy**2) + 1e-6
                angle = np.arctan2(dy, dx)
                # Logarithmic spiral
                p.vx += (-dy / dist * 0.003 - dx * 0.0005 * masses[i])
                p.vy += (dx / dist * 0.003 - dy * 0.0005 * masses[i])

        elif self.mode == "drift":
            for p in self._particles:
                p.vx += np.random.normal(0, 0.001)
                p.vy += np.random.normal(0, 0.001)

        elif self.mode == "explosion":
            cx, cy = 0.5, 0.5
            for p in self._particles:
                dx, dy = p.x - cx, p.y - cy
                dist = np.sqrt(dx**2 + dy**2) + 1e-6
                p.vx += dx / dist * 0.002
                p.vy += dy / dist * 0.002

        # Damping + boundary bounce
        for p in self._particles:
            p.vx *= 0.98
            p.vy *= 0.98
            p.x += p.vx * dt * 60
            p.y += p.vy * dt * 60
            if p.x < 0 or p.x > 1:
                p.vx *= -0.8
                p.x = max(0, min(1, p.x))
            if p.y < 0 or p.y > 1:
                p.vy *= -0.8
                p.y = max(0, min(1, p.y))

    def _theme_colors(self) -> dict:
        themes = {
            "cosmic": {
                "bg": "#03001e",
                "grid": "#1a1040",
                "particle_base": 220,
                "trail_alpha": 0.15,
                "glow": True,
            },
            "neon": {
                "bg": "#0a0a0a",
                "grid": "#1a1a1a",
                "particle_base": 120,
                "trail_alpha": 0.2,
                "glow": True,
            },
            "dark": {
                "bg": "#0D1117",
                "grid": "#1C2333",
                "particle_base": 180,
                "trail_alpha": 0.1,
                "glow": False,
            },
            "matrix": {
                "bg": "#000000",
                "grid": "#003300",
                "particle_base": 90,
                "trail_alpha": 0.3,
                "glow": True,
            },
        }
        return themes.get(self.theme, themes["cosmic"])

    def simulate(self, steps: int = 90, dt: float = 0.016) -> "ParticleField":
        tc = self._theme_colors()
        frame_data = []

        for step in range(steps):
            self._step(dt)
            xs = [p.x for p in self._particles]
            ys = [p.y for p in self._particles]
            sizes = [6 + p.mass * 18 for p in self._particles]
            hue_shift = (step / steps) * 60
            colors = [
                f"hsl({int(p.color_hue + hue_shift) % 360}, 90%, 65%)"
                for p in self._particles
            ]
            frame_data.append((xs[:], ys[:], sizes[:], colors[:]))

        # Build frames
        plotly_frames = []
        for i, (xs, ys, szs, cols) in enumerate(frame_data):
            plotly_frames.append(go.Frame(
                data=[go.Scatter(
                    x=xs, y=ys, mode="markers",
                    marker=dict(
                        size=szs, color=cols,
                        line=dict(width=0.5, color="rgba(255,255,255,0.1)"),
                        opacity=0.9,
                    ),
                )],
                name=f"f{i:03d}",
            ))

        xs0, ys0, szs0, cols0 = frame_data[0]
        self.fig = go.Figure(
            data=[go.Scatter(
                x=xs0, y=ys0, mode="markers",
                marker=dict(size=szs0, color=cols0, opacity=0.9),
            )],
            layout=go.Layout(
                title=dict(text=self.title, font=dict(color="#E8EEFF", size=16)),
                paper_bgcolor=tc["bg"],
                plot_bgcolor=tc["bg"],
                font=dict(color="#8B9BC8"),
                xaxis=dict(gridcolor=tc["grid"], zerolinecolor=tc["grid"],
                            showticklabels=False, range=[0, 1]),
                yaxis=dict(gridcolor=tc["grid"], zerolinecolor=tc["grid"],
                            showticklabels=False, range=[0, 1]),
                showlegend=False,
                updatemenus=[{
                    "buttons": [
                        {"args": [None, {"frame": {"duration": int(dt * 1000), "redraw": False},
                                          "fromcurrent": True}],
                         "label": "▶", "method": "animate"},
                        {"args": [[None], {"frame": {"duration": 0}, "mode": "immediate"}],
                         "label": "⏸", "method": "animate"},
                    ],
                    "direction": "left", "type": "buttons",
                    "x": 0.05, "y": -0.05,
                }],
            ),
            frames=plotly_frames,
        )
        return self

    def show(self) -> "ParticleField":
        if self.fig is None:
            self.simulate()
        self.fig.show()
        return self

    def export(self, filename: str = "particles.html") -> str:
        if self.fig is None:
            self.simulate()
        self.fig.write_html(filename)
        return filename

    def snapshot(self, step: int = 45) -> go.Figure:
        """Static snapshot at a given simulation step (no animation)."""
        saved = [Particle(p.x, p.y, p.mass, p.color_hue) for p in self._particles]
        self._init_particles()
        for _ in range(step):
            self._step()
        tc = self._theme_colors()
        xs = [p.x for p in self._particles]
        ys = [p.y for p in self._particles]
        szs = [6 + p.mass * 18 for p in self._particles]
        cols = [f"hsl({int(p.color_hue)}, 90%, 65%)" for p in self._particles]
        fig = go.Figure(
            data=[go.Scatter(x=xs, y=ys, mode="markers",
                             marker=dict(size=szs, color=cols, opacity=0.9))],
            layout=go.Layout(
                title=self.title,
                paper_bgcolor=tc["bg"], plot_bgcolor=tc["bg"],
                xaxis=dict(showticklabels=False, gridcolor=tc["grid"], range=[0, 1]),
                yaxis=dict(showticklabels=False, gridcolor=tc["grid"], range=[0, 1]),
                showlegend=False,
            ),
        )
        self._particles = saved
        return fig
