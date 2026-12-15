"""Task-owned visual geometry and per-episode material colors."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class VisualCuboid:
    position_env_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    orientation_env_xyzw: tuple[float, float, float, float]
    color_rgb: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class VisualMesh:
    position_env_m: tuple[float, float, float]
    vertices_m: tuple[tuple[float, float, float], ...]
    face_vertex_counts: tuple[int, ...]
    face_vertex_indices: tuple[int, ...]
    color_rgb: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class TaskVisuals:
    cuboids: tuple[VisualCuboid, ...] = ()
    meshes: tuple[VisualMesh, ...] = ()
    assistance_cuboids: tuple[VisualCuboid, ...] = ()
    asset_colors: dict[str, tuple[float, float, float]] = field(default_factory=dict)
