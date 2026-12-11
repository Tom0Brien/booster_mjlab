"""Run a goalkeeper checkpoint from hand-placed situations with a stationary ball.

    uv run python -m booster_mjlab.scripts.scenario_goalkeeper <model_N.pt> [--envs 64] [--video DIR]

Each scenario puts the keeper (standing, default pose) and a ball at rest at fixed spots in the
goal frame (origin at the goal-line centre, +x into the field, +y to the keeper's left when facing
the field), with a little jitter and with half the envs mirrored left/right, then runs the policy
for ``--seconds``. Per env, the first of these counts: own goal (the ball fully over our line
inside the posts), cleared (the ball out of the 2 m x 5 m penalty area), fall (base below 0.35 m);
otherwise the ball is still in the area at the end. ``--video`` also renders one unjittered run per
scenario.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import booster_mjlab.tasks  # noqa: F401  (registers the tasks)
from booster_mjlab.tasks.goalkeeper.mdp.shots import ShotCommand

TASK = "Mjlab-Goalkeeper-Clear-Amp-Flat-DA-Booster-K1"

# name: (keeper x, keeper y, keeper yaw, ball x, ball y)
SCENARIOS: dict[str, tuple[float, float, float, float, float]] = {
    "ball_beside_0.35m": (0.5, 0.0, 0.0, 0.5, 0.35),
    "ball_beside_0.7m": (0.5, 0.0, 0.0, 0.5, 0.7),
    "ball_behind_heels": (0.5, 0.0, 0.0, 0.22, 0.0),
    "ball_on_line_centre_keeper_in_front": (0.6, 0.0, 0.0, 0.1, 0.0),
    "ball_on_line_near_post_keeper_in_front": (0.6, 0.0, 0.0, 0.1, 0.8),
    "ball_on_line_keeper_in_goal_behind_it": (-0.25, 0.0, 0.0, 0.1, 0.0),
    "ball_in_front_1m": (0.3, 0.0, 0.0, 1.0, 0.2),
}


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    q = torch.zeros(len(yaw), 4, device=yaw.device)
    q[:, 0] = torch.cos(yaw / 2)
    q[:, 3] = torch.sin(yaw / 2)
    return q


def _place(env, shot: ShotCommand, spec, jitter: bool) -> torch.Tensor:
    n, dev = env.num_envs, env.device
    kx, ky, kyaw, bx, by = spec
    sign = torch.ones(n, device=dev)
    if jitter:
        sign[n // 2 :] = -1.0
    j = lambda s: (torch.rand(n, device=dev) * 2 - 1) * s if jitter else torch.zeros(n, device=dev)
    robot, ball = env.scene["robot"], env.scene["ball"]
    origins = env.scene.env_origins

    root = robot.data.default_root_state.clone()
    root[:, 0] = kx + j(0.05) + origins[:, 0]
    root[:, 1] = sign * (ky + j(0.05)) + origins[:, 1]
    root[:, 3:7] = _yaw_quat(sign * (kyaw + j(0.15)))
    root[:, 7:] = 0.0
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
    )

    b = torch.zeros(n, 13, device=dev)
    b[:, 0] = bx + j(0.05) + origins[:, 0]
    b[:, 1] = sign * (by + j(0.05)) + origins[:, 1]
    b[:, 2] = shot.cfg.ball_radius + origins[:, 2]
    b[:, 3] = 1.0
    ball.write_root_state_to_sim(b)

    # A loose ball that has already been "kicked" at zero speed: no shot comes.
    shot._kicked[:] = True
    shot._active[:] = False
    shot._loose[:] = True
    shot._on_target[:] = False
    shot._touched_any[:] = False
    return b[:, :2] - origins[:, :2]


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--task", default=TASK)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--only", default=None, help="comma-separated scenario names")
    args = p.parse_args()

    names = args.only.split(",") if args.only else list(SCENARIOS)
    runs = [(args.envs, True, None)]
    if args.video:
        runs.append((1, False, args.video))
    for num_envs, jitter, video in runs:
        env_cfg = load_env_cfg(args.task, play=True)
        env_cfg.scene.num_envs = num_envs
        env_cfg.commands["shot"].resampling_time_range = (1e6, 1e6)
        agent_cfg = load_rl_cfg(args.task)
        agent_cfg.init_checkpoint = None
        agent_cfg.actor_warmup_iterations = 0
        env = ManagerBasedRlEnv(
            cfg=env_cfg, device=args.device, render_mode="rgb_array" if video else None
        )
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = load_runner_cls(args.task)(wrapped, asdict(agent_cfg), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True)
        policy = runner.get_inference_policy(device=args.device)
        shot = env.command_manager.get_term("shot")
        robot, ball = env.scene["robot"], env.scene["ball"]
        steps = int(args.seconds / env.step_dt)

        if jitter:
            print(f"{'scenario':<42} {'cleared':>8} {'own goal':>9} {'fell':>5} {'in area':>8}  {'t clear (s)':>11}  {'touched':>8}")
        for name in names:
            spec = SCENARIOS[name]
            wrapped.reset()
            start = _place(env, shot, spec, jitter)
            obs = wrapped.get_observations()
            n = env.num_envs
            outcome = torch.zeros(n, dtype=torch.long, device=env.device)  # 0 none 1 clr 2 og 3 fell
            t_out = torch.full((n,), float("nan"), device=env.device)
            moved = torch.zeros(n, dtype=torch.bool, device=env.device)
            frames = []
            if True:
                for k in range(steps):
                    obs, _, _, _ = wrapped.step(policy(obs))
                    if video:
                        frames.append(env.render())
                    bxy = ball.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
                    moved |= torch.linalg.norm(bxy - start, dim=-1) > 0.1
                    og = (bxy[:, 0] < -shot.cfg.ball_radius - 0.02) & (bxy[:, 1].abs() < shot.cfg.goal_half_width)
                    clr = (bxy[:, 0] > 2.0) | ((bxy[:, 1].abs() > 2.5) & (bxy[:, 0] > 0.0))
                    fell = robot.data.root_link_pos_w[:, 2] < 0.35
                    new = outcome == 0
                    for code, mask in ((2, og), (1, clr), (3, fell)):
                        hit = new & mask
                        outcome[hit] = code
                        t_out[hit] = (k + 1) * env.step_dt
                        new &= ~hit
            if jitter:
                f = lambda c: int((outcome == c).sum())
                tc = t_out[outcome == 1]
                tcs = f"{float(tc.median()):.1f}" if len(tc) else "-"
                print(f"{name:<42} {f(1):>8} {f(2):>9} {f(3):>5} {f(0):>8}  {tcs:>11}  {int(moved.sum()):>8}   /{n}")
            if video:
                import imageio.v3 as iio

                video.mkdir(parents=True, exist_ok=True)
                res = ["in area", "cleared", "OWN GOAL", "fell"][int(outcome[0])]
                out = video / f"{name}.mp4"
                iio.imwrite(out, frames, fps=round(1 / env.step_dt), codec="libx264")
                print(f"[video] {out}  ({res})")
        env.close()


if __name__ == "__main__":
    main()
