from collections.abc import Mapping
from dataclasses import dataclass

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.numeric_qa import MeasuredAnswer, NumericAnswerGoal

from .task import CupHeightQAConfig, MetricSelectGoal, SurfaceDestination


@dataclass(frozen=True, slots=True)
class CupHeightQAGoal(NumericAnswerGoal, MetricSelectGoal):
    destination: SurfaceDestination
    qa_config: CupHeightQAConfig

    @property
    def tolerance_config(self) -> CupHeightQAConfig:
        return self.qa_config

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            f'cup_{index}_height_m': AnswerField(
                f'Total height of cup {index} from its bottom to the highest point of its straw.', AnswerUnit.LENGTH,
            ) for index in range(1, len(self.object_names) + 1)
        }

    def measured_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> tuple[MeasuredAnswer, ...]:
        indices = sorted(range(len(self.object_names)), key=lambda index: layout.assets[self.object_names[index]].position_m[:2])
        return tuple(
            self.measure(f'cup_{rank}_height', answers,
                         {f'cup_{rank}_height_m': self.destination.candidate_heights_m[index]},
                         self.tolerance_config.height_tolerance_m)
            for rank, index in enumerate(indices, 1)
        )
