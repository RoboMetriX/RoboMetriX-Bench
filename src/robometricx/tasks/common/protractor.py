"""Non-colliding tabletop polar scale geometry."""

import math

from robometricx.tasks.common.visuals import VisualMesh


def protractor_meshes(center_env_m: tuple[float, float, float], radius_m: float) -> tuple[VisualMesh, ...]:
    vertices: list[tuple[float, float, float]] = []

    def line(start: tuple[float, float], end: tuple[float, float], width: float) -> None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        scale = width / (2 * math.hypot(dx, dy))
        nx, ny = -dy * scale, dx * scale
        vertices.extend((
            (start[0] - nx, start[1] - ny, 0.0),
            (end[0] - nx, end[1] - ny, 0.0),
            (end[0] + nx, end[1] + ny, 0.0),
            (start[0] + nx, start[1] + ny, 0.0),
        ))

    def polar(radius: float, degrees: float) -> tuple[float, float]:
        angle = math.radians(degrees)
        return radius * math.cos(angle), radius * math.sin(angle)

    segments = (
        ((0, 1), (1, 1)), ((1, 1), (1, 0.5)), ((1, 0.5), (1, 0)),
        ((0, 0), (1, 0)), ((0, 0.5), (0, 0)), ((0, 1), (0, 0.5)),
        ((0, 0.5), (1, 0.5)),
    )
    digits = ("012345", "12", "01643", "01236", "5612", "05623", "054326", "012", "0123456", "012356")
    letters = {
        "c": (((1, 0.7), (0, 0.7)), ((0, 0.7), (0, 0)), ((0, 0), (1, 0))),
        "m": (((0, 0), (0, 0.7)), ((0, 0.7), (0.5, 0.4)), ((0.5, 0.4), (1, 0.7)), ((1, 0.7), (1, 0))),
        "°": (((0.2, 1), (0.8, 1)), ((0.8, 1), (0.8, 0.7)), ((0.8, 0.7), (0.2, 0.7)), ((0.2, 0.7), (0.2, 1))),
    }

    def label(text: str, center: tuple[float, float], height: float) -> None:
        width = height * 0.55
        advance = width * 1.4
        left = center[0] - (advance * (len(text) - 1) + width) / 2
        bottom = center[1] - height / 2
        for index, char in enumerate(text):
            strokes = tuple(segments[int(s)] for s in digits[int(char)]) if char.isdigit() else letters[char]
            for start, end in strokes:
                line(
                    (left + index * advance + start[0] * width, bottom + start[1] * height),
                    (left + index * advance + end[0] * width, bottom + end[1] * height),
                    0.0016,
                )

    for cm in range(5, math.ceil(radius_m * 100) + 1, 5):
        radius = cm / 100
        for angle in range(0, 360, 2):
            line(polar(radius, angle), polar(radius, angle + 2), 0.0015)
        label(f"{cm}cm", (radius - 0.020, 0.015), 0.016)
    for angle in range(0, 360, 5):
        major = angle % 30 == 0
        line(polar(radius_m - (0.010 if major else 0.004), angle), polar(radius_m, angle), 0.0015)
        if major:
            line(polar(0.055, angle), polar(radius_m, angle), 0.0010)
            label(f"{angle}°", polar(radius_m + 0.030, angle), 0.020)
    background_vertices = ((0.0, 0.0, -0.0002),) + tuple(
        (*polar(radius_m + 0.058, angle), -0.0002) for angle in range(0, 360, 2)
    )
    background = VisualMesh(
        position_env_m=center_env_m, vertices_m=background_vertices,
        face_vertex_counts=(3,) * 180,
        face_vertex_indices=tuple(value for index in range(180) for value in (0, index + 1, (index + 1) % 180 + 1)),
        color_rgb=(0.85, 0.88, 0.90),
    )
    scale = VisualMesh(
        position_env_m=center_env_m, vertices_m=tuple(vertices),
        face_vertex_counts=(4,) * (len(vertices) // 4),
        face_vertex_indices=tuple(range(len(vertices))), color_rgb=(0.02, 0.08, 0.20),
    )
    return background, scale
