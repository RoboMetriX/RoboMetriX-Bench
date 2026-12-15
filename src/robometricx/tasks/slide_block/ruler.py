import math
from typing import Self

from pydantic import model_validator

from robometricx.config.base import FrozenModel, PositiveFloat, PositiveInt, UnitIntervalFloat
from robometricx.skills.geometry import compose_pose
from robometricx.skills.models import Pose
from robometricx.tasks.common.visuals import VisualCuboid

from .geometry import RailGeometry


class RulerConfig(FrozenModel):
    clearance_m: PositiveFloat
    width_m: PositiveFloat
    thickness_m: PositiveFloat
    surface_height_m: PositiveFloat
    minor_interval_mm: PositiveInt
    medium_interval_mm: PositiveInt
    major_interval_mm: PositiveInt
    label_interval_mm: PositiveInt
    tick_lengths_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    tick_widths_m: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    label_tick_length_m: PositiveFloat
    label_tick_width_m: PositiveFloat
    label_width_m: PositiveFloat
    label_height_m: PositiveFloat
    label_spacing_m: PositiveFloat
    label_stroke_m: PositiveFloat
    padding_m: PositiveFloat
    background_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    mark_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]
    accent_color: tuple[UnitIntervalFloat, UnitIntervalFloat, UnitIntervalFloat]

    @model_validator(mode='after')
    def validate_geometry(self) -> Self:
        intervals = (self.minor_interval_mm, self.medium_interval_mm, self.major_interval_mm, self.label_interval_mm)
        if any(b % a for a, b in zip(intervals, intervals[1:])) or self.label_interval_mm % 10:
            raise ValueError('Ruler intervals must nest and labels must be whole centimetres')
        if max(*self.tick_lengths_m, self.label_tick_length_m) + self.label_height_m + self.label_stroke_m + 3 * self.padding_m > self.width_m:
            raise ValueError('Ruler ticks and labels must fit its width')
        if any(width >= interval / 1000 for width, interval in zip(self.tick_widths_m, intervals[:3])):
            raise ValueError('Ruler ticks must be narrower than their intervals')
        if self.label_spacing_m <= self.label_width_m + self.label_stroke_m:
            raise ValueError('Ruler marks and digits must not overlap')
        return self


def rail_rulers(rail_pose_env: Pose, geometry: RailGeometry, style: RulerConfig) -> tuple[VisualCuboid, ...]:
    cuboids = []
    identity = (0.0, 0.0, 0.0, 1.0)
    zero_x_m = geometry.datum_position_base_m[0]
    mark_z_m = style.surface_height_m + style.thickness_m

    def box(x, y, z, width, height, color):
        pose = compose_pose(rail_pose_env, Pose((x, y, z), identity))
        cuboids.append(VisualCuboid(pose.position_m, (width, height, style.thickness_m), pose.orientation_xyzw, color))

    digit_segments = ('abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg', 'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg')
    glyphs = {str(i): segments for i, segments in enumerate(digit_segments)}
    glyphs.update(c='deg', m='abcefh')
    segments = {
        'a': (0, .5, style.label_width_m, style.label_stroke_m),
        'g': (0, 0, style.label_width_m, style.label_stroke_m),
        'd': (0, -.5, style.label_width_m, style.label_stroke_m),
        'b': (.5, .25, style.label_stroke_m, style.label_height_m / 2),
        'c': (.5, -.25, style.label_stroke_m, style.label_height_m / 2),
        'e': (-.5, -.25, style.label_stroke_m, style.label_height_m / 2),
        'f': (-.5, .25, style.label_stroke_m, style.label_height_m / 2),
        'h': (0, .25, style.label_stroke_m, style.label_height_m / 2),
    }
    for side in (-1, 1):
        inner_y_m = side * (geometry.half_width_m + style.clearance_m)
        center_y_m = inner_y_m + side * style.width_m / 2
        label_y_m = inner_y_m + side * (style.width_m - style.padding_m - style.label_height_m / 2)
        turn = -side
        digit_width_m = style.label_width_m + style.label_stroke_m
        unit_width_m = style.label_spacing_m + digit_width_m
        unit_offset_m = (digit_width_m + unit_width_m) / 2 + style.padding_m
        extension_m = unit_offset_m + unit_width_m / 2 + style.padding_m
        box(zero_x_m + geometry.length_m / 2, center_y_m, style.surface_height_m,
            geometry.length_m + 2 * extension_m, style.width_m, style.background_color)

        def label(text, x):
            for index, char in enumerate(text):
                digit_x = x + turn * (index - (len(text) - 1) / 2) * style.label_spacing_m
                for segment in glyphs[char]:
                    dx, dy, width, height = segments[segment]
                    box(digit_x + turn * dx * style.label_width_m,
                        label_y_m + turn * dy * style.label_height_m, mark_z_m, width, height, style.mark_color)

        for mm in range(0, math.floor(geometry.length_m * 1000) + 1, style.minor_interval_mm):
            x = zero_x_m + mm / 1000
            tick_index = 2 if mm % style.major_interval_mm == 0 else 1 if mm % style.medium_interval_mm == 0 else 0
            numbered = mm % style.label_interval_mm == 0
            length = style.label_tick_length_m if numbered else style.tick_lengths_m[tick_index]
            width = style.label_tick_width_m if numbered else style.tick_widths_m[tick_index]
            color = style.accent_color if mm % style.medium_interval_mm == 0 else style.mark_color
            box(x, inner_y_m + side * (style.padding_m + length / 2), mark_z_m,
                width, length, color)
            if numbered:
                label(str(mm // 10), x)
        label('cm', zero_x_m - unit_offset_m)
    return tuple(cuboids)
