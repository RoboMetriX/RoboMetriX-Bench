"""Numeric answer fields and their model-facing units."""

from dataclasses import dataclass
from enum import Enum


class AnswerUnit(Enum):
    UNITLESS = ("", "", 1.0)
    LENGTH = ("_m", "_cm", 100.0)
    ANGLE = ("_deg", "_deg", 1.0)
    AREA = ("_m2", "_cm2", 10000.0)
    VOLUME = ("_m3", "_cm3", 1000000.0)

    def __init__(self, internal_suffix: str, submission_suffix: str, scale: float) -> None:
        self.internal_suffix = internal_suffix
        self.submission_suffix = submission_suffix
        self.scale = scale

    def quantize(self, value: float) -> float:
        return round(value * self.scale, 3) / self.scale

    def format(self, value: float) -> str:
        return f"{round(value * self.scale, 3) + 0.0:.3f}"


@dataclass(frozen=True, slots=True)
class AnswerField:
    description: str
    unit: AnswerUnit

    def submission_name(self, name: str) -> str:
        if self.unit.internal_suffix and name.endswith(self.unit.internal_suffix):
            return name.removesuffix(self.unit.internal_suffix) + self.unit.submission_suffix
        return name

    def to_internal(self, value: float) -> float:
        return round(value, 3) / self.unit.scale

    def quantize(self, value: float) -> float:
        return self.to_internal(value * self.unit.scale)


@dataclass(frozen=True, slots=True)
class UnroundedAnswerField(AnswerField):
    def to_internal(self, value: float) -> float:
        return value / self.unit.scale
