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
    # 75 walk + 8 ball (now + 3 history) + 5 localised goal pose.
    assert ACTOR_DIM == 88
    assert CRITIC_DIM == 107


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
    ball_signs = torch.tensor([1.0, -1.0] * 4)
    assert torch.allclose(ours[:, 75:83], obs[:, 75:83] * ball_signs)
    pose_signs = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0])  # x, y, sin, cos, valid
    assert torch.allclose(ours[:, 83:88], obs[:, 83:88] * pose_signs)


def test_action_scale_and_pose_match_deployment():
    for a, b in zip(_resolve(K1_ACTION_SCALE), DEPLOYED_ACTION_SCALE):
        assert abs(a - b) < 1e-6, (a, b)
    for a, b in zip(_resolve(HOME_KEYFRAME.joint_pos), DEPLOYED_DEFAULT_POSE):
        assert abs(a - b) < 1e-6, (a, b)


def test_curriculum_advances_on_save_rate():
    import types

    import torch

    from booster_mjlab.tasks.goalkeeper.mdp import curriculum as cur
    from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommand, ShotCommandCfg

    term = ShotCommand.__new__(ShotCommand)
    term.cfg = ShotCommandCfg(resampling_time_range=(4.5, 6.0))
    term.window_saved = torch.zeros(())
    term.window_conceded = torch.zeros(())
    term.curriculum_level = 0
    term.curriculum_level_step = 0
    term.last_save_rate = float("nan")
    env = types.SimpleNamespace(
        common_step_counter=0,
        command_manager=types.SimpleNamespace(get_term=lambda name: term),
    )
    stages = [{}, {"distance": (2.0, 5.0)}, {"target_spread": 1.2}]
    kw = dict(
        stages=stages, advance_save_rate=0.65, min_contested=100, min_steps_per_level=10
    )

    def run(step, saved, conceded):
        env.common_step_counter = step
        term.window_saved += saved
        term.window_conceded += conceded
        return cur.shot_difficulty(env, None, "shot", **kw)

    assert run(0, 0, 0)["level"] == 0
    assert run(5, 90, 10)["level"] == 0  # enough shots, too soon on the level
    out = run(20, 0, 0)  # judged: 90 % saved
    assert out["level"] == 1 and term.cfg.ranges.distance == (2.0, 5.0)
    assert run(40, 50, 50)["level"] == 1  # 50 %: stays, tally restarts
    assert float(term.window_saved) == 0.0
    assert run(60, 80, 20)["level"] == 2
    assert term.cfg.ranges.target_spread == 1.2
    assert run(100, 100, 0)["level"] == 2  # no stage past the last


def test_save_only_task_scores_saves_and_intercepts():
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Goalkeeper-Save-Only-Flat-DA-Booster-K1")
    shot = cfg.commands["shot"]
    assert not shot.track_clearance and shot.ranges.loose_prob == 0.0
    assert "clear_state" not in cfg.observations["critic"].terms
    assert {name for name, term in cfg.rewards.items() if term.weight > 0} == {
        "shot_saved", "intercept_alignment",
    }
    assert cfg.rewards["terminated"].weight < cfg.rewards["goal_conceded"].weight < 0
