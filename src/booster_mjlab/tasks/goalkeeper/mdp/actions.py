"""Joint position action whose head targets are owned by a scripted ball tracker.

On the robot, ``skill::Walk`` runs with ``head.policy_controlled: false``: the head targets come
from the look skills (``BoosterHeadRot``), tracked with ``head.kp`` / ``head.kd``, while the policy
still observes the head joints and emits (ignored) head actions. This term reproduces that: the
policy's head outputs are kept in ``last_action`` but the applied head targets come from a
tracker that points the camera at the ball.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HeadTrackerCfg:
    ball_name: str = "ball"
    head_body_name: str = "Head_2"
    yaw_joint: str = "Head_Yaw"
    pitch_joint: str = "Head_Pitch"
    # NUbots HardwareIO clamps BoosterHeadRot to these.
    yaw_limit: tuple[float, float] = (-0.785, 0.785)
    pitch_limit: tuple[float, float] = (-0.3, 1.0)
    max_rate: float = 4.0
    """Slew limit on the tracker setpoint (rad/s)."""


@dataclass(kw_only=True)
class HeadTrackedJointPositionActionCfg(JointPositionActionCfg):
    head_tracker: HeadTrackerCfg | None = None

    def build(self, env: ManagerBasedRlEnv) -> HeadTrackedJointPositionAction:
        return HeadTrackedJointPositionAction(self, env)


class HeadTrackedJointPositionAction(JointPositionAction):
    cfg: HeadTrackedJointPositionActionCfg

    def __init__(self, cfg: HeadTrackedJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._env = env
        self._tracker = cfg.head_tracker
        if self._tracker is not None:
            names = list(self._target_names)
            self._yaw_idx = names.index(self._tracker.yaw_joint)
            self._pitch_idx = names.index(self._tracker.pitch_joint)
            head_ids, _ = self._entity.find_bodies(self._tracker.head_body_name)
            self._head_body_id = head_ids[0]
            self._setpoint = torch.zeros(self.num_envs, 2, device=self.device)
            self._setpoint_valid = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        if self._tracker is not None:
            yaw, pitch = self._track_ball()
            self._processed_actions[:, self._yaw_idx] = yaw
            self._processed_actions[:, self._pitch_idx] = pitch

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if self._tracker is not None:
            self._setpoint_valid[env_ids] = False

    def _track_ball(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._tracker is not None
        tr = self._tracker
        robot: Entity = self._entity
        ball: Entity = self._env.scene[tr.ball_name]
        head_pos = robot.data.body_link_pos_w[:, self._head_body_id]
        to_ball_b = quat_apply_inverse(
            robot.data.root_link_quat_w, ball.data.root_link_pos_w - head_pos
        )
        horiz = torch.linalg.norm(to_ball_b[:, :2], dim=-1).clamp(min=1e-3)
        yaw = torch.atan2(to_ball_b[:, 1], to_ball_b[:, 0]).clamp(*tr.yaw_limit)
        # Positive Head_Pitch rotates the camera axis down.
        pitch = torch.atan2(-to_ball_b[:, 2], horiz).clamp(*tr.pitch_limit)
        desired = torch.stack([yaw, pitch], dim=-1)

        step = tr.max_rate * self._env.step_dt
        delta = (desired - self._setpoint).clamp(-step, step)
        self._setpoint = torch.where(
            self._setpoint_valid[:, None], self._setpoint + delta, desired
        )
        self._setpoint_valid[:] = True
        return self._setpoint[:, 0], self._setpoint[:, 1]
