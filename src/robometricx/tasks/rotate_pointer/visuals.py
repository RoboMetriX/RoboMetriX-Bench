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


def dial_scale(
    center_env_m: tuple[float, float, float], zero_heading_env_rad: float, radius_m: float,
) -> TaskVisuals:
    background: list[tuple[float, float, float]] = []
    printed: list[tuple[float, float, float]] = []
    for index in range(128):
        for radius, angle in ((radius_m+0.004, index), (radius_m+0.085, index),
                              (radius_m+0.085, index+1), (radius_m+0.004, index+1)):
            radians = 2*math.pi*angle/128
            background.append((radius*math.cos(radians), radius*math.sin(radians), 0.0))
    for degrees in range(0, 360, 5):
        radians = zero_heading_env_rad-math.radians(degrees)
        cosine, sine = math.cos(radians), math.sin(radians)
        length_m = 0.022 if degrees % 30 == 0 else 0.014 if degrees % 10 == 0 else 0.008
        width_m = 0.002 if degrees % 30 == 0 else 0.0013 if degrees % 10 == 0 else 0.001
        midpoint_m = radius_m+0.009+length_m/2
        if degrees != 0:
            printed.extend((midpoint_m*cosine+x*cosine-y*sine,
                            midpoint_m*sine+x*sine+y*cosine, 0.002)
                           for x, y in ((-length_m/2,-width_m/2), (length_m/2,-width_m/2),
                                        (length_m/2,width_m/2), (-length_m/2,width_m/2)))
        if degrees % 30 == 0:
            label = scale_label(f'{degrees}°', (0.0, 0.0, 0.0), height_m=0.018)
            printed.extend(((radius_m+0.052)*cosine+x, (radius_m+0.052)*sine+y, 0.002+z)
                           for x, y, z in label.vertices_m)
    return TaskVisuals(
        cuboids=(VisualCuboid(
            (center_env_m[0]+(radius_m+0.020)*math.cos(zero_heading_env_rad),
             center_env_m[1]+(radius_m+0.020)*math.sin(zero_heading_env_rad), center_env_m[2]+0.002),
            (0.022, 0.002, 0.0008),
            (0.0, 0.0, math.sin(zero_heading_env_rad/2), math.cos(zero_heading_env_rad/2)),
            (0.85, 0.015, 0.01),
        ),),
        meshes=(
            VisualMesh(center_env_m, tuple(background), (4,)*128, tuple(range(512)), (0.96, 0.95, 0.88)),
            VisualMesh(center_env_m, tuple(printed), (4,)*(len(printed)//4),
                       tuple(range(len(printed))), (0.015, 0.015, 0.015)),
        ),
    )
