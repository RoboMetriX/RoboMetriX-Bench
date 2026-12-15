"""Stationary height rulers beside the source blocks."""

import math
from typing import Self

from pydantic import model_validator

from robometricx.config.base import (
    FrozenModel,
    PositiveFloat,
    PositiveInt,
    UnitIntervalFloat,
)
from robometricx.skills.geometry import rotate_vector_xyzw
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.visuals import VisualCuboid


class HeightRulerConfig(FrozenModel):
    gap_m: PositiveFloat
    height_m: PositiveFloat
    width_m: PositiveFloat
    thickness_m: PositiveFloat
    tick_interval_cm: PositiveInt
    label_interval_cm: PositiveInt
    minor_tick_length_m: PositiveFloat
    major_tick_length_m: PositiveFloat
    stroke_width_m: PositiveFloat
    mark_depth_m: PositiveFloat
    label_width_m: PositiveFloat
    label_height_m: PositiveFloat
    label_spacing_m: PositiveFloat
    background_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    mark_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    zero_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        if self.label_interval_cm % self.tick_interval_cm:
            raise ValueError("Ruler labels must align with ticks")
        if not math.isclose(self.height_m * 100, round(self.height_m * 100)):
            raise ValueError("Ruler height must be a whole number of centimeters")
        if not self.stroke_width_m < self.minor_tick_length_m <= self.major_tick_length_m < self.width_m / 2:
            raise ValueError("Ruler ticks must leave space for labels")
        if self.label_height_m + self.stroke_width_m >= self.label_interval_cm / 100:
            raise ValueError("Ruler labels must fit between numbered ticks")
        label_span_m = self.label_spacing_m + self.label_width_m + self.stroke_width_m
        if label_span_m + self.major_tick_length_m + 2 * self.stroke_width_m >= self.width_m:
            raise ValueError("Ruler labels and ticks must fit across the face")
        return self


def height_rulers(
    layout: TaskLayout, object_sizes_m: dict[str, tuple[float, float, float]],
    table_top_z_env_m: float, ruler: HeightRulerConfig,
) -> tuple[VisualCuboid, ...]:
    identity = (0.0, 0.0, 0.0, 1.0)
    ticks_per_label = ruler.label_interval_cm // ruler.tick_interval_cm
    panel_height_m = ruler.height_m + 2 * ruler.label_height_m + ruler.stroke_width_m
    cuboids = []
    for name, size_m in object_sizes_m.items():
        placement = layout.assets[name]
        object_half_width_env_m = sum(
            abs(rotate_vector_xyzw(placement.orientation_xyzw, axis)[0]) * length_m / 2
            for axis, length_m in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), size_m, strict=True)
        )
        ruler_x_env_m = placement.position_m[0] - object_half_width_env_m - ruler.gap_m - ruler.width_m / 2
        ruler_y_env_m = placement.position_m[1]
        cuboids.append(VisualCuboid(
            (ruler_x_env_m, ruler_y_env_m, table_top_z_env_m + panel_height_m / 2),
            (ruler.width_m, ruler.thickness_m, panel_height_m), identity, ruler.background_color,
        ))
        for side in (-1, 1):
            face_y_env_m = ruler_y_env_m + side * (ruler.thickness_m + ruler.mark_depth_m) / 2
            x_sign = -side
            for index in range(round(ruler.height_m * 100 / ruler.tick_interval_cm) + 1):
                tick_m = index * ruler.tick_interval_cm / 100
                major = index % ticks_per_label == 0
                tick_width_m = (ruler.width_m if index == 0 else
                                ruler.major_tick_length_m if major else ruler.minor_tick_length_m)
                cuboids.append(VisualCuboid(
                    (ruler_x_env_m + (ruler.width_m - tick_width_m) / 2,
                     face_y_env_m, table_top_z_env_m + tick_m),
                    (tick_width_m, ruler.mark_depth_m, ruler.stroke_width_m), identity,
                    ruler.zero_color if index == 0 else ruler.mark_color,
                ))
                if major:
                    margin_m = (ruler.label_height_m + ruler.stroke_width_m) / 2
                    cuboids.extend(_ruler_label(
                        str(index * ruler.tick_interval_cm),
                        (ruler_x_env_m - ruler.major_tick_length_m / 2, face_y_env_m,
                         table_top_z_env_m + max(tick_m, margin_m)),
                        x_sign, ruler,
                    ))
            cuboids.extend(_ruler_label(
                "cm", (ruler_x_env_m, face_y_env_m,
                       table_top_z_env_m + ruler.height_m + 1.5 * ruler.label_height_m),
                x_sign, ruler,
            ))
    return tuple(cuboids)


def _ruler_label(
    text: str, position_env_m: tuple[float, float, float], x_sign: int, ruler: HeightRulerConfig,
) -> tuple[VisualCuboid, ...]:
    glyphs = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg",
              "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg",
              "c": "ged", "m": "geic"}
    segments = {
        "a": (0, 0.5, ruler.label_width_m, ruler.stroke_width_m),
        "g": (0, 0, ruler.label_width_m, ruler.stroke_width_m),
        "d": (0, -0.5, ruler.label_width_m, ruler.stroke_width_m),
        "f": (-0.5, 0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
        "b": (0.5, 0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
        "e": (-0.5, -0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
        "c": (0.5, -0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
        "i": (0, -0.25, ruler.stroke_width_m, ruler.label_height_m / 2),
    }
    x_env_m, y_env_m, z_env_m = position_env_m
    return tuple(VisualCuboid(
        (x_env_m + x_sign * ((index - (len(text) - 1) / 2) * ruler.label_spacing_m
                           + segments[segment][0] * ruler.label_width_m),
         y_env_m, z_env_m + segments[segment][1] * ruler.label_height_m),
        (segments[segment][2], ruler.mark_depth_m, segments[segment][3]),
        (0, 0, 0, 1), ruler.mark_color,
    ) for index, digit in enumerate(text) for segment in glyphs[digit])
