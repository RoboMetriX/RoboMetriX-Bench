"""Joint position control with feedforward support for the arm's weight."""

from isaaclab.envs.mdp.actions import JointPositionAction


class GravityCompensatedJointPositionAction(JointPositionAction):
    """Apply absolute joint position targets and gravity compensation."""

    def apply_actions(self) -> None:
        super().apply_actions()
        gravity = self._asset.data.gravity_compensation_forces.torch[:, self._joint_ids]
        self._asset.set_joint_effort_target_index(target=gravity, joint_ids=self._joint_ids)
