"""Task-local numeric labels for visual measurement."""

from robometricx.tasks.common.visuals import VisualMesh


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
