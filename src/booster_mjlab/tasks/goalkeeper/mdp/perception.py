"""Causal approximation of the NUSim camera and the image-time ball track used by Keep."""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat


class TrackedBall:
    """Share one accepted track between the actor's observation history and its gaze.

    Sample the physical camera at exposure time, deliver on the next policy tick, and
    smooth the accepted positions with a constant-velocity alpha-beta filter. Its gains
    approximate the kick response of BallLocalisation. Camera misses never provide labels.
    """

    def __init__(self, cfg, env):
        n, device = env.num_envs, env.device
        robot = env.scene["robot"]
        self.head = robot.find_bodies("Head_2")[0][0]
        self.offset = torch.tensor([0.075, 0.0, 0.089], device=device).expand(n, 3)
        self.vertical = math.tan(math.radians(95.7 / 2))
        self.horizontal = self.vertical * 544 / 448
        self.floor_z = env.scene.env_origins[:, 2] + cfg.params["radius"]
        self.phase = torch.zeros(n, device=device)
        self.rate = torch.empty_like(self.phase)
        self.bias = torch.zeros(n, 2, device=device)
        self.position = torch.zeros_like(self.offset)
        self.velocity = torch.zeros_like(self.position)
        self.pending = torch.zeros_like(self.position)
        self.candidate = torch.zeros_like(self.position)
        self.valid_frame = torch.zeros(n, device=device, dtype=torch.bool)
        self.pending_reset = torch.ones_like(self.valid_frame)
        self.exposure = torch.full((n,), -10000, device=device, dtype=torch.long)
        self.candidate_tick = torch.full_like(self.exposure, -10000)
        self.history = torch.zeros(n, 16, 3, device=device)
        self.last_step = -1
        self.index = 0
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.pending_reset[ids] = True
        self.valid_frame[ids] = False
        self.exposure[ids] = -10000
        self.candidate_tick[ids] = -10000
        self.velocity[ids] = 0
        self.phase[ids] = torch.rand_like(self.phase[ids])
        self.rate[ids] = torch.empty_like(self.rate[ids]).uniform_(27, 30)
        # Small residual range-scale and bearing offsets, fixed per camera/episode.
        self.bias[ids] = torch.randn_like(self.bias[ids]) * 0.02

    def camera_origin(self, robot):
        return robot.data.body_link_pos_w[:, self.head] + quat_apply(
            robot.data.body_link_quat_w[:, self.head], self.offset
        )

    def _capture(self, robot, ball, dt):
        camera = self.camera_origin(robot)
        delta = ball - camera
        local = quat_apply_inverse(robot.data.body_link_quat_w[:, self.head], delta)
        x = local[:, 0]
        visible = (
            (x > 0)
            & (local[:, 1].abs() < self.horizontal * x)
            & (local[:, 2].abs() < self.vertical * x)
        )
        xy = delta[:, :2]
        distance = xy.norm(dim=-1)
        # Feet occlude some near-ground observations. Frustum checks also use measured pitch.
        miss = torch.where(distance < 0.5, 0.65, 0.15)
        self.phase += self.rate * dt
        self.valid_frame = (
            (self.phase >= 1) & visible & (distance < 8) & (torch.rand_like(x) > miss)
        )
        self.phase.remainder_(1)
        noise = torch.randn_like(xy)
        tail = torch.rand_like(x) < 0.04
        noise *= ((0.025 + 0.022 * distance) * torch.where(tail, 4.0, 1.0))[:, None]
        scale, bearing = self.bias.unbind(-1)
        across = torch.stack((-xy[:, 1], xy[:, 0]), dim=-1)
        self.pending[:, :2] = (
            ball[:, :2] + scale[:, None] * xy + bearing[:, None] * across + noise
        )
        self.pending[:, 2] = self.floor_z

    def _deliver(self, tick, dt):
        # pending came from tick-1. Associate before updating. A distant/stale track
        # needs two consistent frames to switch, including when a new shot is placed.
        elapsed = ((tick - 1 - self.exposure) * dt).clamp_min(dt)
        prediction = self.position + self.velocity * elapsed.clamp_max(0.1)[:, None]
        residual = self.pending - prediction
        fresh = elapsed < 0.5
        update = self.valid_frame & fresh & (residual.norm(dim=-1) < 0.35 + 8 * elapsed)
        candidate_age = (tick - 1 - self.candidate_tick) * dt
        consistent = (candidate_age < 0.20) & (
            (self.pending - self.candidate).norm(dim=-1) < 0.30 + 8 * candidate_age
        )
        acquire = self.valid_frame & ~update & consistent
        tentative = self.valid_frame & ~update & ~acquire
        velocity = self.velocity + 0.20 * residual / elapsed[:, None]
        velocity *= 8 / velocity.norm(dim=-1, keepdim=True).clamp_min(8)
        self.velocity = torch.where(update[:, None], velocity, self.velocity)
        self.velocity = torch.where(acquire[:, None], 0.0, self.velocity)
        self.position = torch.where(
            update[:, None], prediction + 0.70 * residual, self.position
        )
        self.position = torch.where(acquire[:, None], self.pending, self.position)
        self.exposure = torch.where(update | acquire, tick - 1, self.exposure)
        self.candidate = torch.where(tentative[:, None], self.pending, self.candidate)
        self.candidate_tick = torch.where(tentative, tick - 1, self.candidate_tick)
        self.candidate_tick.masked_fill_(update | acquire, -10000)

    def __call__(self, env, radius):
        robot = env.scene["robot"]
        base = robot.data.root_link_pos_w
        heading = yaw_quat(robot.data.root_link_quat_w)
        # The initial 3 m prior is robot-relative. A ball placement within an episode
        # never resets the track or manufactures observations in the past.
        fallback = torch.zeros_like(base)
        fallback[:, 0] = 3.0
        fallback = base + quat_apply(heading, fallback)
        fallback[:, 2] = self.floor_z
        self.position = torch.where(
            self.pending_reset[:, None], fallback, self.position
        )
        self.history = torch.where(
            self.pending_reset[:, None, None], fallback[:, None], self.history
        )
        self.pending_reset.zero_()
        tick = env.common_step_counter
        if self.last_step != tick:
            self._deliver(tick, env.step_dt)
            self._capture(robot, env.scene["ball"].data.root_link_pos_w, env.step_dt)
            self.last_step = tick
            self.index = (self.index + 1) % 16
            coast = ((tick - self.exposure) * env.step_dt).clamp(0, 0.1)
            self.history[:, self.index] = self.position + coast[:, None] * self.velocity
        terms = [
            quat_apply_inverse(
                heading, self.history[:, (self.index - lag) % 16] - base
            )[:, :2]
            for lag in (0, 5, 10, 15)
        ]
        return (torch.cat(terms, dim=-1) / 3.0).clamp(-2, 2)
