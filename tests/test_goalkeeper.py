"""Lightweight checks that need no simulator (run with ``uv run pytest tests``)."""

import re

import torch

from booster_mjlab.robots.booster_k1.k1_constants import (
    HOME_KEYFRAME,
    K1_ACTION_SCALE,
    K1_JOINT_ORDER,
)
from booster_mjlab.tasks.goalkeeper.mdp.symmetry import (
    ACTOR_DIM,
    CRITIC_DIM,
    flip_actions,
    flip_actor_obs,
    flip_critic_obs,
)
from booster_mjlab.tasks.velocity.mdp.observations import flip_k1_policy_obs_left_right

# NUbots module/skill/Walk/data/config/Walk.yaml (PR #2052), JointIndexK1 order.
DEPLOYED_ACTION_SCALE = (
    0.375, 0.375, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35,
    0.2125, 0.2375, 0.1196875, 0.35, 0.1915, 0.1915,
    0.2125, 0.2375, 0.1196875, 0.35, 0.1915, 0.1915,
)  # fmt: skip
DEPLOYED_DEFAULT_POSE = (
    0, 0, 0, -1.4, 0, -0.4, 0, 1.4, 0, 0.4,
    -0.4, 0, 0, 0.8, -0.4, 0, -0.4, 0, 0, 0.8, -0.4, 0,
)  # fmt: skip


def _resolve(table: dict[str, float], default: float = 0.0) -> list[float]:
    out = []
    for name in K1_JOINT_ORDER:
        hits = [v for k, v in table.items() if re.fullmatch(k, name)]
        out.append(hits[0] if hits else default)
    return out


def test_layout_dims():
    assert ACTOR_DIM == 77
    assert CRITIC_DIM == 96


def test_mirror_is_an_involution():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, ACTOR_DIM, generator=g)
    c = torch.randn(64, CRITIC_DIM, generator=g)
    u = torch.randn(64, 22, generator=g)
    assert torch.allclose(flip_actor_obs(flip_actor_obs(a)), a)
    assert torch.allclose(flip_critic_obs(flip_critic_obs(c)), c)
    assert torch.allclose(flip_actions(flip_actions(u)), u)


def test_mirror_matches_walk_training_mirror():
    """The first 75 dims must mirror exactly as in the walk's training."""
    obs = torch.randn(32, ACTOR_DIM)
    ours = flip_actor_obs(obs)
    assert torch.allclose(ours[:, :75], flip_k1_policy_obs_left_right(obs[:, :75]))
    assert torch.allclose(ours[:, 75:], obs[:, 75:] * torch.tensor([1.0, -1.0]))


def test_action_scale_and_pose_match_deployment():
    for a, b in zip(_resolve(K1_ACTION_SCALE), DEPLOYED_ACTION_SCALE):
        assert abs(a - b) < 1e-6, (a, b)
    for a, b in zip(_resolve(HOME_KEYFRAME.joint_pos), DEPLOYED_DEFAULT_POSE):
        assert abs(a - b) < 1e-6, (a, b)
