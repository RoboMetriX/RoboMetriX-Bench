from robometricx.config.base import FrozenModel, NonNegativeFloat, PositiveFloat


class QAConfig(FrozenModel):
    tolerance_mm: PositiveFloat
    numeric_epsilon_mm: NonNegativeFloat
    angle_tolerance_deg: PositiveFloat
