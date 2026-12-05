"""
PhysicsLayout & ForceGraph — Spring/gravity-based chart layouts.
Data relationships become living force systems.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Literal


class ForceNode:
    __slots__ = ("id", "x", "y", "vx", "vy", "mass", "label", "value", "color")

    def __init__(self, node_id: str, x: float, y: float, mass: float = 1.0,
                 label: str = "", value: float = 0.0, color: str = "#6B9FFF"):
        self.id = node_id
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.mass = mass
        self.label = label or node_id
        self.value = value
        self.color = color


class ForceEdge:
    __slots__ = ("source", "target", "strength", "label")

    def __init__(self, source: str, target: str, strength: float = 1.0, label: str = ""):
        self.source = source
        self.target = target
        self.strength = strength
        self.label = label


class ForceGraph:
    """
    Force-directed graph with real physics simulation.
    Nodes repel each other, edges act as springs.
    Perfect for: org charts, knowledge graphs, network analysis.

    Example:
        g = ForceGraph()
        g.add_node('AI', mass=3.0, color='#6B9FFF')
        g.add_node('ML', mass=2.0)
        g.add_edge('AI', 'ML', strength=2.0)
        g.simulate(steps=200).show()
    """

    def __init__(self, title: str = "Force Graph", theme: str = "dark"):
        self.nodes: dict[str, ForceNode] = {}
        self.edges: list[ForceEdge] = []
        self.title = title
        self.theme = theme
        self.fig: go.Figure | None = None
        self._rng = np.random.default_rng(42)

    def add_node(
        self,
        node_id: str,
        label: str = "",
        mass: float = 1.0,
        value: float = 0.0,
        color: str = "#6B9FFF",
    ) -> "ForceGraph":
        angle = self._rng.uniform(0, 2 * np.pi)
        r = self._rng.uniform(0.1, 0.9)
        self.nodes[node_id] = ForceNode(
            node_id=node_id, x=0.5 + r * np.cos(angle) * 0.4,
            y=0.5 + r * np.sin(angle) * 0.4,
            mass=max(0.1, mass), label=label, value=value, color=color,
        )
        return self

    def add_edge(
        self,
        source: str,
        target: str,
        strength: float = 1.0,
        label: str = "",
    ) -> "ForceGraph":
        self.edges.append(ForceEdge(source, target, strength, label))
        return self

    @classmethod
    def from_adjacency(
        cls,
        df: pd.DataFrame,
        source_col: str,
        target_col: str,
        weight_col: str | None = None,
        node_size_col: str | None = None,
        title: str = "Network Graph",
    ) -> "ForceGraph":
        g = cls(title=title)
        for _, row in df.iterrows():
            src, tgt = str(row[source_col]), str(row[target_col])
            if src not in g.nodes:
                g.add_node(src)
            if tgt not in g.nodes:
                g.add_node(tgt)
            w = float(row[weight_col]) if weight_col and weight_col in row else 1.0
            g.add_edge(src, tgt, strength=w)
        return g

    def _simulate_step(self, k: float = 0.05, repulsion: float = 0.003,
                        damping: float = 0.85, dt: float = 0.016) -> None:
        nodes = list(self.nodes.values())
        positions = np.array([[n.x, n.y] for n in nodes])
        forces = np.zeros_like(positions)

        # Repulsion between all nodes
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff) + 1e-6
                if dist < 0.5:
                    force = repulsion * nodes[i].mass * nodes[j].mass / (dist ** 2)
                    f_vec = diff / dist * force
                    forces[i] += f_vec
                    forces[j] -= f_vec

        # Spring forces along edges
        node_ids = [n.id for n in nodes]
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        for edge in self.edges:
            if edge.source not in id_to_idx or edge.target not in id_to_idx:
                continue
            i, j = id_to_idx[edge.source], id_to_idx[edge.target]
            diff = positions[j] - positions[i]
            dist = np.linalg.norm(diff) + 1e-6
            rest = 0.2 / max(0.1, edge.strength)
            spring_force = k * edge.strength * (dist - rest) * diff / dist
            forces[i] += spring_force
            forces[j] -= spring_force

        # Center gravity (weak)
        center = np.array([0.5, 0.5])
        for i, n in enumerate(nodes):
            forces[i] += (center - positions[i]) * 0.0008

        # Update velocities and positions
        for i, n in enumerate(nodes):
            n.vx = (n.vx + forces[i, 0] / n.mass) * damping
            n.vy = (n.vy + forces[i, 1] / n.mass) * damping
            n.x = max(0.02, min(0.98, n.x + n.vx * dt * 60))
            n.y = max(0.02, min(0.98, n.y + n.vy * dt * 60))

    def simulate(self, steps: int = 300) -> "ForceGraph":
        for _ in range(steps):
            self._simulate_step()

        bg = "#0D1117" if self.theme == "dark" else "#FAFAFA"
        grid_c = "#1C2333" if self.theme == "dark" else "#E2E8F0"
        text_c = "#C9D1D9" if self.theme == "dark" else "#2D3748"

        edge_traces = []
        for edge in self.edges:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                continue
            src, tgt = self.nodes[edge.source], self.nodes[edge.target]
            width = 0.5 + edge.strength * 1.5
            edge_traces.append(go.Scatter(
                x=[src.x, tgt.x, None],
                y=[src.y, tgt.y, None],
                mode="lines",
                line=dict(width=max(0.3, abs(width)), color=f"rgba(100,150,255,{max(0.05, min(0.8, 0.2 + edge.strength * 0.3))})"),
                hoverinfo="skip",
                showlegend=False,
            ))

        nodes = list(self.nodes.values())
        sizes = [10 + n.mass * 15 for n in nodes]
        node_trace = go.Scatter(
            x=[n.x for n in nodes],
            y=[n.y for n in nodes],
            mode="markers+text",
            marker=dict(
                size=sizes,
                color=[n.color for n in nodes],
                line=dict(width=1.5, color="rgba(255,255,255,0.3)"),
                opacity=0.9,
            ),
            text=[n.label for n in nodes],
            textposition="top center",
            textfont=dict(size=10, color=text_c),
            hovertemplate=[
                f"<b>{n.label}</b><br>Mass: {n.mass:.1f}<extra></extra>"
                for n in nodes
            ],
            showlegend=False,
        )

        self.fig = go.Figure(
            data=edge_traces + [node_trace],
            layout=go.Layout(
                title=dict(text=self.title, font=dict(color=text_c, size=16)),
                paper_bgcolor=bg, plot_bgcolor=bg,
                xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0, 1]),
                yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0, 1]),
                hovermode="closest",
                showlegend=False,
                margin=dict(l=10, r=10, t=50, b=10),
            ),
        )
        return self

    def show(self) -> "ForceGraph":
        if self.fig is None:
            self.simulate()
        self.fig.show()
        return self

    def export(self, filename: str = "force_graph.html") -> str:
        if self.fig is None:
            self.simulate()
        self.fig.write_html(filename)
        return filename


class PhysicsLayout:
    """
    Apply spring/gravity physics to arrange standard chart elements.
    Useful for bubble charts, scatter plots, and clustering visualizations.
    """

    def __init__(self, df: pd.DataFrame, x: str, y: str,
                 size: str | None = None, color: str | None = None,
                 label: str | None = None):
        self.df = df.copy()
        self.x_col = x
        self.y_col = y
        self.size_col = size
        self.color_col = color
        self.label_col = label
        self.fig: go.Figure | None = None

    def render(self, title: str = "Physics Layout",
               avoid_overlap: bool = True) -> "PhysicsLayout":
        if self.df.empty or self.x_col not in self.df.columns or self.y_col not in self.df.columns:
            self.fig = go.Figure(layout=go.Layout(title=title))
            return self
        x = np.nan_to_num(self.df[self.x_col].values.astype(float), nan=0.0)
        y = np.nan_to_num(self.df[self.y_col].values.astype(float), nan=0.0)

        if avoid_overlap:
            pos = np.column_stack([
                (x - x.min()) / (x.max() - x.min() + 1e-9),
                (y - y.min()) / (y.max() - y.min() + 1e-9),
            ])
            # Seed deterministic jitter so identical points can repel each other
            rng = np.random.default_rng(42)
            pos += rng.uniform(-1e-4, 1e-4, pos.shape)
            for _ in range(50):
                for i in range(len(pos)):
                    diffs = pos - pos[i]
                    dists = np.linalg.norm(diffs, axis=1) + 1e-6
                    close = (dists < 0.08) & (dists > 1e-7)
                    if close.any():
                        repulsion = -(diffs[close] / dists[close, None] ** 2).sum(axis=0) * 0.001
                        pos[i] = np.clip(pos[i] + repulsion, 0, 1)
            x = pos[:, 0]
            y = pos[:, 1]

        sizes = None
        if self.size_col and self.size_col in self.df.columns:
            sv = np.nan_to_num(self.df[self.size_col].values.astype(float), nan=0.0)
            sizes = 8 + 40 * (sv - sv.min()) / (sv.max() - sv.min() + 1e-9)
        else:
            sizes = np.full(len(x), 12.0)

        colors = "#6B9FFF"
        if self.color_col and self.color_col in self.df.columns:
            cv = self.df[self.color_col].values.astype(float)
            colors = cv

        labels = None
        if self.label_col and self.label_col in self.df.columns:
            labels = self.df[self.label_col].astype(str).tolist()

        self.fig = go.Figure(
            data=[go.Scatter(
                x=x, y=y,
                mode="markers" + ("+text" if labels else ""),
                marker=dict(
                    size=sizes, color=colors,
                    colorscale="Viridis" if not isinstance(colors, str) else None,
                    showscale=not isinstance(colors, str),
                    line=dict(width=1, color="rgba(255,255,255,0.2)"),
                    opacity=0.85,
                ),
                text=labels,
                textposition="top center",
                textfont=dict(size=9),
            )],
            layout=go.Layout(
                title=title,
                paper_bgcolor="#0D1117", plot_bgcolor="#0D1117",
                font=dict(color="#C9D1D9"),
                xaxis=dict(gridcolor="#1C2333", zerolinecolor="#2D3748"),
                yaxis=dict(gridcolor="#1C2333", zerolinecolor="#2D3748"),
            ),
        )
        return self

    def show(self) -> "PhysicsLayout":
        if self.fig is None:
            self.render()
        self.fig.show()
        return self

    def export(self, filename: str = "physics_layout.html") -> str:
        if self.fig is None:
            self.render()
        self.fig.write_html(filename)
        return filename
