"""A stand-and-strafe keeper using the unmodified velocity policy."""

import torch


DEFAULT_STRAFE_SPEED = 0.32


def intercept_command(
    obs: torch.Tensor, max_speed: float = DEFAULT_STRAFE_SPEED
) -> torch.Tensor:
    """Convert Keep's heading-frame ball history into a walk command [vx, vy, wz]."""
    # Keep transforms all four samples into the *current* heading frame.
    ball = obs[:, 75:83].reshape(-1, 4, 2) * 3.0
    now = ball[:, 0]
    velocity = (now - ball[:, 3]) / 0.30
    # Require approach on both intervals in the window. A held track or a single
    # jump from the initial ball prior should not send the keeper sideways.
    approach = torch.minimum(
        (ball[:, 1, 0] - now[:, 0]) / 0.10,
        (ball[:, 3, 0] - ball[:, 1, 0]) / 0.20,
    )
    confidence = ((approach - 0.20) / 0.45).clamp(0.0, 1.0)
    time_to_keeper = (now[:, 0] / (-velocity[:, 0]).clamp_min(0.20)).clamp(0.0, 1.2)
    error = now[:, 1] + time_to_keeper * velocity[:, 1]
    # An already covered shot calls for standing. Keep a short lateral step
    # available until the ball reaches the body, then release the command.
    outside = (error.abs() - 0.10).clamp_min(0.0)
    lateral = error.sign() * (outside * 1.2).clamp_max(max_speed)
    lateral *= confidence * (now[:, 0] / 0.15).clamp(0.0, 1.0)
    zero = torch.zeros_like(lateral)
    return torch.stack((zero, lateral, zero), dim=1)
