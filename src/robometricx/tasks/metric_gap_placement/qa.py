from collections.abc import Mapping

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.numeric_qa import MeasuredAnswer, NumericAnswerGoal

from .task import MetricGapPlacementGoal, MetricGapQAConfig


class MetricGapQAGoal(NumericAnswerGoal, MetricGapPlacementGoal):
    @property
    def tolerance_config(self) -> MetricGapQAConfig:
        if self.config.qa is None:
            raise ValueError('Surface-gap QA settings are required')
        return self.config.qa

    def answer_schema(self) -> dict[str, AnswerField]:
        return {f'reference_{axis}_m': AnswerField(
            f'Fixed block center environment {axis.upper()} coordinate.', AnswerUnit.LENGTH,
        ) for axis in ('x', 'y')}

    def measured_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> tuple[MeasuredAnswer, ...]:
        p = layout.parameters
        return (self.measure(
            'reference', answers, {'reference_x_m': p['reference_x_env_m'], 'reference_y_m': p['line_y_env_m']},
            self.tolerance_config.reference_tolerance_m,
        ),)
