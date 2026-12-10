"""Shot difficulty curriculum (step-based stages, like the velocity command curriculum)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_RANGE_FIELDS = ("distance", "angle", "arrival_speed", "hold_time", "target_spread")


def shot_difficulty(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    stages: list[dict],
) -> dict[str, torch.Tensor]:
    """Apply every stage whose ``step`` (env steps) has been reached, in order."""
    del env_ids
    cfg = cast(ShotCommandCfg, env.command_manager.get_term(command_name).cfg)
    level = 0
    for i, stage in enumerate(stages):
        if env.common_step_counter >= stage["step"]:
            level = i
            for key in _RANGE_FIELDS:
                if key in stage:
                    setattr(cfg.ranges, key, stage[key])
    r = cfg.ranges
    return {
        "level": torch.tensor(float(level)),
        "arrival_speed_max": torch.tensor(r.arrival_speed[1]),
        "distance_max": torch.tensor(r.distance[1]),
        "angle_max_deg": torch.tensor(r.angle[1] * 57.2958),
        "target_spread": torch.tensor(float(r.target_spread)),
    }
