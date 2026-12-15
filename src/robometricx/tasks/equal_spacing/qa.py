from collections.abc import Mapping

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.numeric_qa import MeasuredAnswer, NumericAnswerGoal

from .task import EqualSpacingGoal, EqualSpacingQAConfig


class EqualSpacingQAGoal(NumericAnswerGoal, EqualSpacingGoal):
    @property
    def tolerance_config(self) -> EqualSpacingQAConfig:
        if self.config.qa is None:
            raise ValueError('Equal-spacing QA settings are required')
        return self.config.qa

    def answer_schema(self) -> dict[str, AnswerField]:
        return {
            f'start_{axis}_m': AnswerField(
                f'Environment {axis.upper()} coordinate of the red start mark.', AnswerUnit.LENGTH,
            ) for axis in ('x', 'y')
        }

    def measured_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> tuple[MeasuredAnswer, ...]:
        p = layout.parameters
        return (self.measure(
            'start', answers, {'start_x_m': p['line_start_x_env_m'], 'start_y_m': p['line_y_env_m']},
            self.tolerance_config.position_tolerance_m,
        ),)
