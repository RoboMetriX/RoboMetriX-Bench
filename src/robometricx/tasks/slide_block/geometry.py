import json
from dataclasses import dataclass
from pathlib import Path

from robometricx.config.base import FrozenModel, Name
from robometricx.tasks.common.articulated_object import ArticulatedObjects


class ReferenceConfig(FrozenModel):
    carriage_plate_prim: Name
    datum_cap_prim: Name
    end_cap_prim: Name


@dataclass(frozen=True, slots=True)
class RailGeometry:
    reference_point_carriage_m: tuple[float, float, float]
    datum_position_base_m: tuple[float, float, float]
    length_m: float
    half_width_m: float


def rail_geometry(objects: ArticulatedObjects, asset_name: str, config: ReferenceConfig) -> RailGeometry:
    from pxr import Usd, UsdGeom

    asset = objects.assets[asset_name]
    metadata = json.loads(Path(asset.metadata_path).read_text())
    stage = Usd.Stage.Open(str(asset.usd_path))
    root = stage.GetPrimAtPath(metadata['root_prim'])
    carriage = stage.GetPrimAtPath(metadata['grasp_frame'])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])

    def bounds(path, frame):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(f'Missing slide-block reference geometry: {path}')
        return cache.ComputeRelativeBound(prim, frame).ComputeAlignedRange()

    plate = bounds(config.carriage_plate_prim, carriage)
    datum = bounds(config.datum_cap_prim, root)
    end = bounds(config.end_cap_prim, root)
    low, high = plate.GetMin(), plate.GetMax()
    return RailGeometry(
        ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2]),
        (datum.GetMax()[0], (datum.GetMin()[1] + datum.GetMax()[1]) / 2, datum.GetMin()[2]),
        end.GetMin()[0] - datum.GetMax()[0],
        max(abs(datum.GetMin()[1]), abs(datum.GetMax()[1]), abs(end.GetMin()[1]), abs(end.GetMax()[1])),
    )
