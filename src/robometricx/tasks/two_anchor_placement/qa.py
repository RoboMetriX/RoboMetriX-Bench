from collections.abc import Mapping

from robometricx.tasks.common.answers import AnswerField, AnswerUnit
from robometricx.tasks.common.layout import TaskLayout
from robometricx.tasks.common.numeric_qa import MeasuredAnswer, NumericAnswerGoal

from .task import TwoAnchorGoal, TwoAnchorQAConfig


class TwoAnchorQAGoal(NumericAnswerGoal, TwoAnchorGoal):
    @property
    def tolerance_config(self) -> TwoAnchorQAConfig:
        if self.config.qa is None:
            raise ValueError('Two-anchor QA settings are required')
        return self.config.qa

    def answer_schema(self) -> dict[str, AnswerField]:
        return {f'{color}_{axis}_m': AnswerField(
            f'{color.capitalize()} marker center environment {axis.upper()} coordinate.', AnswerUnit.LENGTH,
        ) for color in ('red', 'blue') for axis in ('x', 'y')}

    def measured_answers(self, layout: TaskLayout, answers: Mapping[str, float]) -> tuple[MeasuredAnswer, ...]:
        p, cfg = layout.parameters, self.tolerance_config
        return tuple(
            self.measure(color, answers, {f'{color}_{axis}_m': p[f'{color}_anchor_{axis}_env_m'] for axis in ('x', 'y')},
                         cfg.reference_tolerance_m)
            for color in ('red', 'blue')
        )
