"""Task-local numeric labels for visual measurement."""

import math

from robometricx.tasks.common.visuals import TaskVisuals, VisualCuboid, VisualMesh


def scale_label(
    text: str, position_env_m: tuple[float, float, float],
    height_m: float = 0.012,
    color_rgb: tuple[float, float, float] = (0.03, 0.03, 0.03),
) -> VisualMesh:
    glyphs = {
        '0': ('111','101','101','101','111'), '1': ('010','110','010','010','111'),
        '2': ('111','001','111','100','111'), '3': ('111','001','111','001','111'),
        '4': ('101','101','111','001','001'), '5': ('111','100','111','001','111'),
        '6': ('111','100','111','101','111'), '7': ('111','001','010','010','010'),
        '8': ('111','101','111','101','111'), '9': ('111','101','111','001','111'),
        '-': ('000','000','111','000','000'), '+': ('000','010','111','010','000'),
        'c': ('000','111','100','100','111'), 'm': ('000','000','111','111','101'),
        'X': ('101','101','010','101','101'), 'Y': ('101','101','010','010','010'),
        '°': ('111','101','111','000','000'), ' ': ('000',)*5,
    }
    cell_m = height_m/5
    vertices = []
    for index, character in enumerate(text):
        for row, pixels in enumerate(glyphs[character]):
            for column, pixel in enumerate(pixels):
                if pixel == '1':
                    x = (4*index+column-2*len(text))*cell_m
                    y = (2-row)*cell_m
                    vertices.extend(((x,y,0.), (x+cell_m,y,0.),
                                     (x+cell_m,y+cell_m,0.), (x,y+cell_m,0.)))
    return VisualMesh(position_env_m, tuple(vertices), (4,)*(len(vertices)//4),
                      tuple(range(len(vertices))), color_rgb)

def ruler_visuals(
    origin_env_m: tuple[float, float, float], direction_env: tuple[float, float],
    first_mm: int, last_mm: int, height_m: float,
) -> TaskVisuals:
    dx, dy = direction_env
    first_m, last_m = first_mm/1000, last_mm/1000
    midpoint_m = (first_m+last_m)/2
    yaw_rad = math.atan2(dy, dx)
    orientation_env_xyzw = (0.0, 0.0, math.sin(yaw_rad/2), math.cos(yaw_rad/2))
    vertices: list[tuple[float, float, float]] = []

    def rectangle(x0: float, x1: float, y0: float, y1: float) -> None:
        vertices.extend((dx*x-dy*y, dy*x+dx*y, height_m+0.002)
                        for x, y in ((x0,y0), (x1,y0), (x1,y1), (x0,y1)))

    def label(text: str, along_m: float) -> None:
        x, y = dx*along_m-dy*0.009, dy*along_m+dx*0.009
        mesh = scale_label(text, (0.0, 0.0, 0.0), height_m=0.018)
        vertices.extend((x+vx, y+vy, height_m+0.002+vz) for vx, vy, vz in mesh.vertices_m)

    for mm in range(first_mm, last_mm+1):
        if mm != 0:
            length_m = 0.022 if mm % 50 == 0 else 0.018 if mm % 10 == 0 else 0.012 if mm % 5 == 0 else 0.007
            width_m = 0.0016 if mm % 50 == 0 else 0.0012 if mm % 10 == 0 else 0.0007 if mm % 5 == 0 else 0.00035
            along_m = mm/1000
            rectangle(along_m-width_m/2, along_m+width_m/2, -0.031, -0.031+length_m)
        if mm % 50 == 0:
            label(str(mm//10), mm/1000)
    label('cm', first_m-0.030)
    for y in (-0.032, 0.032):
        rectangle(first_m-0.045, last_m+0.045, y-0.0004, y+0.0004)
    for x in (first_m-0.045, last_m+0.045):
        rectangle(x-0.0004, x+0.0004, -0.032, 0.032)

    return TaskVisuals(
        cuboids=(
            VisualCuboid(
                (origin_env_m[0]+dx*midpoint_m, origin_env_m[1]+dy*midpoint_m, origin_env_m[2]+height_m/2),
                (last_m-first_m+0.10, 0.070, height_m), orientation_env_xyzw, (0.96, 0.95, 0.88),
            ),
            VisualCuboid(
                (origin_env_m[0]+dy*0.020, origin_env_m[1]-dx*0.020, origin_env_m[2]+height_m+0.002),
                (0.0016, 0.022, 0.0008), orientation_env_xyzw, (0.85, 0.015, 0.01),
            ),
        ),
        meshes=(VisualMesh(origin_env_m, tuple(vertices), (4,)*(len(vertices)//4),
                           tuple(range(len(vertices))), (0.015, 0.015, 0.015)),),
    )
