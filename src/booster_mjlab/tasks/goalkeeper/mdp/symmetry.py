"""Left/right mirror augmentation for the goalkeeper observation layout.

The mirror is the world reflection y -> -y about the goal's centre line; the goal, the shot
distribution and the robot are all symmetric under it.
"""

from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from booster_mjlab.tasks.velocity.mdp.observations import (
    K1_INVERTED_JOINT_INDICES,
    _switch_k1_joints_left_right,
)

# (name, size, kind) where kind is a sign tuple, "joints" or "swap2".
ACTOR_BLOCKS: tuple[tuple[str, int, object], ...] = (
    # booster_mjlab velocity policy layout (same signs as flip_k1_policy_obs_left_right).
    ("base_ang_vel", 3, (-1.0, 1.0, -1.0)),
    ("projected_gravity", 3, (1.0, -1.0, 1.0)),
    ("joint_pos", 22, "joints"),
    ("joint_vel", 22, "joints"),
    ("actions", 22, "joints"),
    ("command", 3, (1.0, -1.0, -1.0)),
    # Goalkeeper extension: ball now + 3 history entries, then the localised goal pose
    # [x, y, sin yaw, cos yaw, valid].
    ("ball", 8, (1.0, -1.0) * 4),
    ("goal_pose_localised", 5, (1.0, -1.0, -1.0, 1.0, 1.0)),
)
CRITIC_EXTRA_BLOCKS: tuple[tuple[str, int, object], ...] = (
    ("base_lin_vel", 3, (1.0, -1.0, 1.0)),
    ("ball_pos", 3, (1.0, -1.0, 1.0)),
    ("ball_vel", 3, (1.0, -1.0, 1.0)),
    ("goal_pose", 4, (1.0, -1.0, 1.0, -1.0)),
    ("shot_state", 4, (-1.0, 1.0, 1.0, 1.0)),
    ("foot_contact", 2, "swap2"),
)
# Clearing variant only: appended after the blocks above, all mirror-invariant.
CLEAR_CRITIC_BLOCKS: tuple[tuple[str, int, object], ...] = (
    ("clear_state", 4, (1.0, 1.0, 1.0, 1.0)),
)
ACTOR_DIM = sum(b[1] for b in ACTOR_BLOCKS)
CRITIC_DIM = ACTOR_DIM + sum(b[1] for b in CRITIC_EXTRA_BLOCKS)


def _flip(obs: torch.Tensor, blocks) -> torch.Tensor:
    out = obs.clone()
    i = 0
    for _, size, kind in blocks:
        seg = obs[:, i : i + size]
        if kind == "joints":
            out[:, i : i + size] = _switch_k1_joints_left_right(
                seg, K1_INVERTED_JOINT_INDICES
            )
        elif kind == "swap2":
            out[:, i : i + size] = seg[:, [1, 0]]
        else:
            out[:, i : i + size] = seg * seg.new_tensor(kind)
        i += size
    assert i == obs.shape[1], f"layout covers {i} dims, obs has {obs.shape[1]}"
    return out


def flip_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    return _flip(obs, ACTOR_BLOCKS)


def flip_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    blocks = ACTOR_BLOCKS + CRITIC_EXTRA_BLOCKS
    if obs.shape[1] == CRITIC_DIM + sum(b[1] for b in CLEAR_CRITIC_BLOCKS):
        blocks = blocks + CLEAR_CRITIC_BLOCKS
    return _flip(obs, blocks)


def flip_actions(actions: torch.Tensor) -> torch.Tensor:
    return _switch_k1_joints_left_right(actions, K1_INVERTED_JOINT_INDICES)


def augment_symmetries(
    env: VecEnv, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    del env
    if obs is not None:
        actor, critic = obs["actor"], obs["critic"]
        n = actor.shape[0]
        obs = TensorDict(
            {
                "actor": torch.cat([actor, flip_actor_obs(actor)], dim=0),
                "critic": torch.cat([critic, flip_critic_obs(critic)], dim=0),
            },
            batch_size=(2 * n,),
        )
    if actions is not None:
        actions = torch.cat([actions, flip_actions(actions)], dim=0)
    return obs, actions
