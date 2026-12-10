"""Runner for fine-tuning an imported walk policy.

* ``init_checkpoint``: actor (and critic, when present and shape-compatible) weights to start
  from. Optimizer state and iteration counter start fresh. Use the output of
  ``booster_mjlab.scripts.import_onnx_policy``.
* ``actor_warmup_iterations``: the actor is frozen for this many PPO updates so the freshly
  initialised critic can learn the new task's values before policy gradients touch a gait that
  already works. The learning rate is held at its initial value during warm-up (the adaptive
  schedule would otherwise ramp it up while the frozen actor's KL is zero).
* Export and metadata are the stock booster_mjlab ones (input ``obs``, output ``actions``,
  normaliser baked in), i.e. what NUbots ``skill::Walk`` loads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from booster_mjlab.amp.runners.amp_on_policy_runner import (
    AmpOnPolicyRunner,
    AmpOnPolicyRunnerCfg,
)
from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg
from booster_mjlab.rl.runner import BoosterOnPolicyRunner


@dataclass
class GoalkeeperRunnerCfg(RslRlOnPolicyRunnerCfg):
    init_checkpoint: str | None = None
    """Checkpoint to initialise the actor (and critic, if compatible) from."""
    actor_warmup_iterations: int = 300
    """PPO updates with a frozen actor at the start of training (critic warm-up)."""
    reset_init_std: bool = True
    """Reset the action std to the configured ``init_std`` after loading ``init_checkpoint``.

    A loaded std above ``std_range`` would sit at the clamp with zero gradient forever."""


class _FineTuneMixin:
    """Initial checkpoint, critic warm-up and actor-only loading, shared by both runners."""

    def _setup_fine_tune(self) -> None:
        init = self.cfg.get("init_checkpoint")
        if init:
            self._load_init(init)
        self._warmup_left = int(self.cfg.get("actor_warmup_iterations", 0) or 0)
        if self._warmup_left > 0:
            self._wrap_update_for_warmup()

    def _load_init(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        actor = self.alg._raw_actor
        actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        print(f"[INFO] Initialised actor from {path}")
        if self.cfg.get("reset_init_std", True):
            dist = actor.distribution
            init_std = float(
                self.cfg["actor"].get("distribution_cfg", {}).get("init_std", 0.2)
            )
            with torch.no_grad():
                if getattr(dist, "std_type", "scalar") == "log":
                    dist.log_std_param.fill_(math.log(init_std))
                else:
                    dist.std_param.fill_(init_std)
            print(f"[INFO] Reset action std to {init_std}")
        critic_sd = ckpt.get("critic_state_dict")
        if critic_sd is not None:
            own = self.alg._raw_critic.state_dict()
            if all(k in own and own[k].shape == v.shape for k, v in critic_sd.items()):
                self.alg._raw_critic.load_state_dict(critic_sd)
                print("[INFO] Initialised critic from the same checkpoint")
            else:
                print(
                    "[INFO] Critic in checkpoint is incompatible; training it from scratch"
                )

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location=None,
    ):
        """Accept actor-only checkpoints (e.g. from the importer) for ``play`` and resume."""
        if load_cfg is None:
            keys = torch.load(path, map_location="cpu", weights_only=False).keys()
            if "optimizer_state_dict" not in keys:
                load_cfg = {"actor": True, "critic": "critic_state_dict" in keys}
        return super().load(path, load_cfg, strict, map_location)  # type: ignore[misc]

    def _wrap_update_for_warmup(self) -> None:
        alg = self.alg
        original_update = alg.update
        base_lr = float(self.cfg["algorithm"]["learning_rate"])
        actor_params = list(alg._raw_actor.parameters())

        def update(*args, **kwargs):
            warm = self._warmup_left > 0
            if warm:
                for p in actor_params:
                    p.requires_grad_(False)
            try:
                out = original_update(*args, **kwargs)
            finally:
                if warm:
                    for p in actor_params:
                        p.requires_grad_(True)
                    self._warmup_left -= 1
                    alg.learning_rate = base_lr
                    for group in alg.optimizer.param_groups:
                        group["lr"] = base_lr
                    if self._warmup_left == 0:
                        print("[INFO] Critic warm-up finished; actor unfrozen")
            return out

        alg.update = update  # type: ignore[method-assign]


class GoalkeeperOnPolicyRunner(_FineTuneMixin, BoosterOnPolicyRunner):
    def __init__(
        self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self._setup_fine_tune()


@dataclass
class GoalkeeperAmpRunnerCfg(AmpOnPolicyRunnerCfg):
    """AMP runner cfg with the goalkeeper fine-tuning options (see ``GoalkeeperRunnerCfg``)."""

    init_checkpoint: str | None = None
    actor_warmup_iterations: int = 300
    reset_init_std: bool = True


class GoalkeeperAmpOnPolicyRunner(_FineTuneMixin, AmpOnPolicyRunner):
    """Goalkeeper fine-tune with the walk's AMP style reward (adversarial motion prior).

    The discriminator is trained from scratch; during the critic warm-up it sees the frozen
    walk policy, so the style reward is calibrated on the walk's own motion before the actor
    starts to change.
    """

    def __init__(
        self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self._setup_fine_tune()
