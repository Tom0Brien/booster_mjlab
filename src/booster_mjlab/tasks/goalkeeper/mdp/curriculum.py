"""Shot difficulty curriculum, advanced on the keeper's save rate.

The save rate is saves / (saves + goals conceded), summed over all envs: shots that go wide or
stop short untouched are left out, so it measures only shots the keeper had to deal with. A
level is judged once at least ``min_contested`` such shots have been seen since the last
judgement and ``min_steps_per_level`` env steps have passed on the level. If the rate reaches
``advance_save_rate`` the next stage is applied; either way the tally starts again, so each
judgement uses recent play only. Levels never go back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommand, ShotCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_RANGE_FIELDS = ("distance", "angle", "arrival_speed", "hold_time", "target_spread")


def _apply(cfg: ShotCommandCfg, stages: list[dict], level: int) -> None:
    """Apply stages 0..level in order (later stages override earlier ones)."""
    for stage in stages[: level + 1]:
        for key in _RANGE_FIELDS:
            if key in stage:
                setattr(cfg.ranges, key, stage[key])


def shot_difficulty(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    stages: list[dict],
    advance_save_rate: float = 0.65,
    min_contested: int = 10_000,
    min_steps_per_level: int = 200 * 24,
    start_level: int = 0,
) -> dict[str, torch.Tensor]:
    del env_ids
    term = cast(ShotCommand, env.command_manager.get_term(command_name))
    cfg = term.cfg
    if term.curriculum_level_step == 0:
        # First call: fine-tunes from a keeper that finished the curriculum can start at the top.
        term.curriculum_level = min(start_level, len(stages) - 1)
        _apply(cfg, stages, term.curriculum_level)
        term.curriculum_level_step = max(int(env.common_step_counter), 1)

    saved, conceded = float(term.window_saved), float(term.window_conceded)
    on_level = int(env.common_step_counter) - term.curriculum_level_step
    if saved + conceded >= min_contested and on_level >= min_steps_per_level:
        term.pop_window()
        term.last_save_rate = saved / (saved + conceded)
        if (
            term.last_save_rate >= advance_save_rate
            and term.curriculum_level < len(stages) - 1
        ):
            term.curriculum_level += 1
            term.curriculum_level_step = int(env.common_step_counter)
            _apply(cfg, stages, term.curriculum_level)

    r = cfg.ranges
    return {
        "level": torch.tensor(float(term.curriculum_level)),
        "save_rate": torch.tensor(term.last_save_rate),
        "arrival_speed_max": torch.tensor(r.arrival_speed[1]),
        "distance_max": torch.tensor(r.distance[1]),
        "angle_max_deg": torch.tensor(r.angle[1] * 57.2958),
        "target_spread": torch.tensor(float(r.target_spread)),
    }
