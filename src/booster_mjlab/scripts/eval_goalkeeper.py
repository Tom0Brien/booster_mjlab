"""Evaluate a goalkeeper checkpoint: shot outcomes, clearances and motion smoothness.

    uv run python -m booster_mjlab.scripts.eval_goalkeeper <model_N.pt> [--task ...] [--steps 3000]

Runs the training env (sensor corruption on, the hardest curriculum stage, deterministic
actions) so variants can be compared on the same shots. The default task is the clearing
variant, which also tracks clearances and loose balls; the saving keeper can be evaluated in it
too (it just is not rewarded for clearing). Smoothness numbers are per-step means over all envs
and steps; compare them between checkpoints, they have no absolute target.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import booster_mjlab.tasks  # noqa: F401  (registers the tasks)
from booster_mjlab.tasks.goalkeeper.intercept import (
    DEFAULT_STRAFE_SPEED,
    intercept_command,
)
from booster_mjlab.tasks.goalkeeper.mdp.perception import TrackedBall
from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommand

TASK = "Mjlab-Goalkeeper-Clear-Flat-DA-Booster-K1"


def _shuffle_command(env, vy: float, period_s: float) -> torch.Tensor:
    """Walk command for the moving-walk baseline: side-steps of ``vy`` m/s, alternating left and
    right every half ``period_s``, so the walk shuffles across the goal like a keeper."""
    t = env.episode_length_buf.float() * env.step_dt
    sign = torch.where(torch.remainder(t, period_s) < period_s / 2, 1.0, -1.0)
    cmd = torch.zeros(env.num_envs, 3, device=env.device)
    cmd[:, 1] = vy * sign
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--walk-shuffle",
        type=float,
        default=None,
        metavar="VY",
        help="Feed the actor a side-step command of VY m/s (for evaluating the original walk moving).",
    )
    parser.add_argument(
        "--intercept-walk", action="store_true",
        help="Feed a walk widened to 88 inputs the lateral intercept command.",
    )
    parser.add_argument(
        "--ready-trial", action="store_true",
        help="Face the field near goal centre and use level-0 shots without loose balls.",
    )
    parser.add_argument(
        "--intercept-speed", type=float, default=DEFAULT_STRAFE_SPEED,
        help="Maximum lateral speed for --intercept-walk (m/s).",
    )
    args = parser.parse_args()
    if args.intercept_speed <= 0:
        parser.error("intercept speed must be positive")
    if args.intercept_walk and args.walk_shuffle is not None:
        parser.error("choose a single walk controller")

    torch.manual_seed(args.seed)
    env_cfg = load_env_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    cur = env_cfg.curriculum["shot_difficulty"].params
    cur["start_level"] = len(cur["stages"]) - 1
    if args.ready_trial:
        pose = env_cfg.events["reset_base"].params["pose_range"]
        pose.update(x=(0.3, 0.5), y=(-0.15, 0.15), yaw=(-0.10, 0.10))
        cur["start_level"] = 0
        shot_cfg = env_cfg.commands["shot"]
        shot_cfg.track_clearance = False
        shot_cfg.ranges.loose_prob = 0.0
    cur["min_contested"] = 10**12  # never re-judge
    if args.walk_shuffle is not None:
        term = env_cfg.observations["actor"].terms["command"]
        term.func = _shuffle_command
        term.params = {"vy": args.walk_shuffle, "period_s": 2.0}
    agent_cfg = load_rl_cfg(args.task)
    agent_cfg.init_checkpoint = None
    agent_cfg.actor_warmup_iterations = 0
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(args.task)(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True)
    policy = runner.get_inference_policy(device=args.device)

    shot = env.command_manager.get_term("shot")
    assert isinstance(shot, ShotCommand)
    robot = env.scene["robot"]
    feet = env.scene["feet_ground_contact"]
    foot_sites = robot.find_sites(("left_foot", "right_foot"))[0]

    totals: dict[str, float] = {
        k: 0.0
        for k in (
            "saved",
            "conceded",
            "stopped",
            "touched",
            "cleared",
            "own_goal",
            "loose_in_danger_s",
            "falls",
        )
    }
    smooth: dict[str, float] = {
        k: 0.0
        for k in (
            "action_rate",
            "action_acc",
            "joint_vel_rms",
            "joint_acc_rms",
            "torque_rms",
            "ang_vel_xy",
            "foot_slip",
            "contact_switch_hz",
        )
    }
    shot_motion = torch.zeros(3, device=env.device)  # field x speed, y speed, sample count
    term = env.termination_manager
    early_causes = {
        name: torch.zeros((), dtype=torch.long, device=env.device)
        for name in term.active_terms if not term.get_term_cfg(name).time_out
    }
    heights: list[torch.Tensor] = []
    track = env.observation_manager.get_term_cfg("actor", "ball").func
    ball = env.scene["ball"]
    approach_rows = []
    prev_contact = None
    n = env.num_envs
    dt = env.step_dt

    # Measure actual motion after a sustained lateral request in each direction.
    strafe_ticks = torch.zeros(n, dtype=torch.int, device=env.device)
    strafe_samples = torch.zeros(2, device=env.device)
    strafe_speed_sum = torch.zeros_like(strafe_samples)
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args.steps):
            if args.intercept_walk:
                command = intercept_command(obs["actor"], args.intercept_speed)
                obs["actor"][:, 72:75] = command
                lateral = command[:, 1]
                sign = torch.sign(lateral).int()
                streak = torch.where(strafe_ticks.sign() == sign, strafe_ticks + sign, sign)
                strafe_ticks = torch.where(lateral.abs() >= 0.15, streak, 0)
                # Sample velocity before stepping to avoid post-reset states.
                moving = torch.stack((strafe_ticks <= -10, strafe_ticks >= 10))
                vy = robot.data.root_link_lin_vel_b[:, 1]
                strafe_speed_sum += (moving * vy).sum(dim=1)
                strafe_samples += moving.sum(dim=1)
            actions = policy(obs)
            obs, _, dones, extras = wrapped.step(actions)
            if args.intercept_walk:
                strafe_ticks.masked_fill_(dones.bool(), 0)
            o = shot.outcomes()
            totals["saved"] += float(o.saved.sum())
            totals["conceded"] += float(o.conceded.sum() + o.own_goal.sum())
            totals["stopped"] += float(o.stopped.sum())
            totals["touched"] += float(o.touched.sum())
            totals["cleared"] += float(o.cleared.sum())
            totals["own_goal"] += float(o.own_goal.sum())
            totals["loose_in_danger_s"] += float(o.loose_in_danger.sum()) * dt
            early_end = dones.bool() & ~term.time_outs
            totals["falls"] += float(early_end.sum())
            for name, count in early_causes.items():
                count += (early_end & term.get_term(name)).sum()

            am = env.action_manager
            smooth["action_rate"] += float(
                torch.sum(torch.square(am.action - am.prev_action), dim=1).mean()
            )
            smooth["action_acc"] += float(
                torch.abs(am.action - 2 * am.prev_action + am.prev_prev_action).mean()
            )
            d = robot.data
            on_shot = shot.in_flight & shot.on_target & ~dones.bool()
            shot_motion[:2] += (d.root_link_lin_vel_w[:, :2].abs() * on_shot[:, None]).sum(dim=0)
            shot_motion[2] += on_shot.sum()
            smooth["joint_vel_rms"] += float(torch.square(d.joint_vel).mean().sqrt())
            smooth["joint_acc_rms"] += float(torch.square(d.joint_acc).mean().sqrt())
            smooth["torque_rms"] += float(
                torch.square(d.actuator_force).mean().sqrt()
            )
            smooth["ang_vel_xy"] += float(
                torch.sum(torch.square(d.root_link_ang_vel_b[:, :2]), dim=1).mean()
            )
            contact = feet.data.found > 0
            v_foot = torch.linalg.norm(d.site_lin_vel_w[:, foot_sites, :2], dim=-1)
            smooth["foot_slip"] += float((v_foot * contact).sum(dim=1).mean())
            if prev_contact is not None:
                smooth["contact_switch_hz"] += (
                    float((contact != prev_contact).float().sum(dim=1).mean()) / dt
                )
            prev_contact = contact
            heights.append(d.root_link_pos_w[:, 2].clone())
            if isinstance(track, TrackedBall):
                true_ball = ball.data.root_link_pos_w
                approach = (
                    shot.in_flight
                    & (true_ball[:, 0] - d.root_link_pos_w[:, 0] > 0.35)
                    & (ball.data.root_link_lin_vel_w[:, 0] < -0.65)
                )
                age = (env.common_step_counter - track.exposure) * dt
                error = (track.history[:, track.index, :2] - true_ball[:, :2]).norm(
                    dim=-1
                )
                approach_rows.append(torch.stack((approach, age, error), dim=-1))

    for k in smooth:
        smooth[k] /= args.steps
    h = torch.stack(heights)
    contested = totals["saved"] + totals["conceded"]
    sim_s = args.steps * dt * n
    result = {
        "checkpoint": str(args.checkpoint),
        "intercept_walk": args.intercept_walk,
        "ready_trial": args.ready_trial,
        "walk_shuffle": args.walk_shuffle,
        "intercept_speed": args.intercept_speed if args.intercept_walk else None,
        "task": args.task,
        "seed": args.seed,
        "num_envs": n,
        "steps": args.steps,
        "sim_minutes": sim_s / 60.0,
        **totals,
        "save_rate": totals["saved"] / max(contested, 1.0),
        "falls_per_min": totals["falls"] / (sim_s / 60.0),
        "early_end_causes": {name: int(count) for name, count in early_causes.items()},
        "clears_per_save": totals["cleared"] / max(totals["saved"], 1.0),
        "loose_s_per_min": totals["loose_in_danger_s"] / (sim_s / 60.0),
        **smooth,
        "base_height_p1": float(torch.quantile(h.flatten()[::7], 0.01)),
        "base_height_mean": float(h.mean()),
    }
    if shot_motion[2] > 0:
        depth_speed, lateral_speed = (shot_motion[:2] / shot_motion[2]).tolist()
        result["on_shot_abs_depth_speed_m_s"] = depth_speed
        result["on_shot_abs_lateral_speed_m_s"] = lateral_speed
    if args.intercept_walk:
        for index, direction in enumerate(("right", "left")):
            count = int(strafe_samples[index])
            result[f"strafe_{direction}_samples"] = count
            if count:
                result[f"strafe_{direction}_mean_vy_m_s"] = float(strafe_speed_sum[index]) / count
    if approach_rows:
        samples = torch.cat(approach_rows)
        samples = samples[samples[:, 0].bool()]
        result["approach_samples"] = len(samples)
        if len(samples):
            result["approach_stale_1s_fraction"] = float((samples[:, 1] > 1.0).float().mean())
            fresh = samples[samples[:, 1] < 0.15, 2]
            if len(fresh):
                result["approach_fresh_error_median_m"] = float(fresh.median())
    width = max(len(k) for k in result)
    for k, v in result.items():
        print(f"{k:<{width}}  {v:.4g}" if isinstance(v, float) else f"{k:<{width}}  {v}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()
