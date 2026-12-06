"""
VizForge Motion Design Engine
==============================
Physics-based animations, particle systems, data morphing, and
cinematic transitions. Zero external animation library required.

Usage:
    from vizforge.motion import DataMorph, ParticleField, GenerativeChart
    morph = DataMorph(df1, df2)
    morph.animate(duration=2.0, easing='spring').export('morph.html')
"""
from .cinematic import CinematicScene, DataCinema, SceneDirector
from .generative import FractalData, GenerativeChart, LissajousData, SpiroData
from .morph import DataMorph
from .particles import ParticleField
from .physics import ForceGraph, PhysicsLayout

__all__ = [
    "DataMorph",
    "ParticleField",
    "PhysicsLayout",
    "ForceGraph",
    "GenerativeChart",
    "SpiroData",
    "LissajousData",
    "FractalData",
    "CinematicScene",
    "SceneDirector",
    "DataCinema",
]
