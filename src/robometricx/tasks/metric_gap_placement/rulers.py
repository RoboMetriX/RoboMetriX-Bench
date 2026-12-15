"""Numbered tabletop measurement aids independent of task answers."""

import math
from typing import Self

from pydantic import model_validator

from robometricx.config.base import FrozenModel, PositiveFloat, PositiveInt, UnitIntervalFloat

from robometricx.tasks.common.visuals import VisualCuboid


class LinearRulerConfig(FrozenModel):
    offset_y_m: PositiveFloat
    width_m: PositiveFloat
    thickness_m: PositiveFloat
    z_offset_m: PositiveFloat
    mark_offset_m: PositiveFloat
    tick_interval_cm: PositiveInt
    label_interval_cm: PositiveInt
    minor_tick_length_m: PositiveFloat
    major_tick_length_m: PositiveFloat
    stroke_width_m: PositiveFloat
    label_width_m: PositiveFloat
    label_height_m: PositiveFloat
    label_spacing_m: PositiveFloat
    padding_m: PositiveFloat
    background_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    mark_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]

    @model_validator(mode='after')
    def validate_geometry(self) -> Self:
        if self.label_interval_cm % self.tick_interval_cm:
            raise ValueError('Ruler labels must coincide with ticks')
        if not self.stroke_width_m < self.minor_tick_length_m <= self.major_tick_length_m:
            raise ValueError('Ruler ticks must be longer than their stroke width')
        if self.major_tick_length_m + self.label_height_m + 3 * self.padding_m > self.width_m:
            raise ValueError('Ruler width must contain separated ticks and labels')
        if self.label_spacing_m <= self.label_width_m + self.stroke_width_m:
            raise ValueError('Ruler digits must not overlap')
        return self


def linear_ruler(
    start_env_m: tuple[float, float, float], length_m: float, style: LinearRulerConfig,
) -> tuple[VisualCuboid, ...]:
    x_start_m, line_y_m, table_z_m = start_env_m
    y_m = line_y_m + style.offset_y_m
    z_m = table_z_m + style.z_offset_m
    identity = (0.0, 0.0, 0.0, 1.0)
    max_cm = math.floor(length_m * 100 + 1e-8)
    label_extent_m = len(str(max_cm)) * style.label_spacing_m / 2 + style.padding_m
    cuboids = [VisualCuboid(
        (x_start_m + length_m / 2, y_m, z_m),
        (length_m + 2 * label_extent_m, style.width_m, style.thickness_m),
        identity, style.background_color,
    )]
    mark_z_m = z_m + style.thickness_m + style.mark_offset_m
    label_y_m = y_m + style.width_m / 2 - style.padding_m - style.label_height_m / 2
    digits = ('abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg',
              'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg')
    segments = {
        'a': (0.0, 0.5, style.label_width_m, style.stroke_width_m),
        'g': (0.0, 0.0, style.label_width_m, style.stroke_width_m),
        'd': (0.0, -0.5, style.label_width_m, style.stroke_width_m),
        'b': (0.5, 0.25, style.stroke_width_m, style.label_height_m / 2),
        'c': (0.5, -0.25, style.stroke_width_m, style.label_height_m / 2),
        'e': (-0.5, -0.25, style.stroke_width_m, style.label_height_m / 2),
        'f': (-0.5, 0.25, style.stroke_width_m, style.label_height_m / 2),
    }
    for mark_cm in range(0, max_cm + 1, style.tick_interval_cm):
        x_m = x_start_m + mark_cm / 100
        major = mark_cm % style.label_interval_cm == 0
        tick_length_m = style.major_tick_length_m if major else style.minor_tick_length_m
        cuboids.append(VisualCuboid(
            (x_m, y_m - style.width_m / 2 + style.padding_m + tick_length_m / 2, mark_z_m),
            (style.stroke_width_m, tick_length_m, style.thickness_m), identity, style.mark_color,
        ))
        if not major:
            continue
        label = str(mark_cm)
        for digit_index, digit in enumerate(label):
            digit_x_m = x_m + (digit_index - (len(label) - 1) / 2) * style.label_spacing_m
            for segment in digits[int(digit)]:
                dx, dy, width_m, height_m = segments[segment]
                cuboids.append(VisualCuboid(
                    (digit_x_m + dx * style.label_width_m,
                     label_y_m + dy * style.label_height_m, mark_z_m),
                    (width_m, height_m, style.thickness_m), identity, style.mark_color,
                ))
    return tuple(cuboids)
