"""Goalkeeper task registration.

* ``Mjlab-Goalkeeper-Flat-DA-Booster-K1``: with left/right mirror augmentation, as the walk
  policy was trained (recommended).
* ``Mjlab-Goalkeeper-Flat-Booster-K1``: without augmentation.
* ``Mjlab-Goalkeeper-Clear-Flat-DA-Booster-K1``: the clearing variant (with augmentation).
* ``Mjlab-Goalkeeper-Clear-Amp-Flat-DA-Booster-K1``: the clearing variant trained from the
  original walk with the walk's AMP style reward, to keep its gait for hardware.
"""

from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.tasks.goalkeeper.rl import (
    GoalkeeperAmpOnPolicyRunner,
    GoalkeeperOnPolicyRunner,
)

from .env_cfgs import (
    goalkeeper_env_cfg,
    goalkeeper_perception_env_cfg,
    goalkeeper_save_only_env_cfg,
    goalkeeper_scratch_env_cfg,
)
from .rl_cfg import goalkeeper_amp_runner_cfg, goalkeeper_runner_cfg

for suffix, symmetric in (("", False), ("-DA", True)):
    register_mjlab_task(
        task_id=f"Mjlab-Goalkeeper-Flat{suffix}-Booster-K1",
        env_cfg=goalkeeper_env_cfg(),
        play_env_cfg=goalkeeper_env_cfg(play=True),
        rl_cfg=goalkeeper_runner_cfg(symmetric=symmetric),
        runner_cls=GoalkeeperOnPolicyRunner,
    )

# Clearing variant: also gets the ball out of the penalty area after a save. Same actor layout
# (88 inputs), so NUbots skill::Keep loads either ONNX. Fine-tune from a saving keeper.
register_mjlab_task(
    task_id="Mjlab-Goalkeeper-Clear-Flat-DA-Booster-K1",
    env_cfg=goalkeeper_env_cfg(clear=True),
    play_env_cfg=goalkeeper_env_cfg(play=True, clear=True),
    rl_cfg=goalkeeper_runner_cfg(symmetric=True, clear=True),
    runner_cls=GoalkeeperOnPolicyRunner,
)

_amp_rl_cfg = goalkeeper_amp_runner_cfg()
register_mjlab_task(
    task_id="Mjlab-Goalkeeper-Clear-Amp-Flat-DA-Booster-K1",
    env_cfg=goalkeeper_env_cfg(clear=True, amp=True),
    play_env_cfg=goalkeeper_env_cfg(play=True, clear=True, amp=True),
    rl_cfg=_amp_rl_cfg,
    runner_cls=GoalkeeperAmpOnPolicyRunner,
)

_perception_rl = goalkeeper_amp_runner_cfg()
_perception_rl.style_reward_weight = 0.5
_perception_rl.warm_start = True
_perception_rl.actor_warmup_iterations = 0
register_mjlab_task(
    task_id="Mjlab-Goalkeeper-Perception-Amp-Flat-DA-Booster-K1",
    env_cfg=goalkeeper_perception_env_cfg(),
    play_env_cfg=goalkeeper_perception_env_cfg(play=True),
    rl_cfg=_perception_rl,
    runner_cls=GoalkeeperAmpOnPolicyRunner,
)

_save_only_rl = goalkeeper_runner_cfg()
_save_only_rl.experiment_name = "k1_goalkeeper_save_only"
register_mjlab_task(
    task_id="Mjlab-Goalkeeper-Save-Only-Flat-DA-Booster-K1",
    env_cfg=goalkeeper_save_only_env_cfg(),
    play_env_cfg=goalkeeper_save_only_env_cfg(play=True),
    rl_cfg=_save_only_rl,
    runner_cls=GoalkeeperOnPolicyRunner,
)

_scratch_rl = goalkeeper_runner_cfg()
_scratch_rl.experiment_name = "k1_goalkeeper_scratch"
_scratch_rl.actor_warmup_iterations = 0
_scratch_rl.algorithm.learning_rate = 0.0005
_scratch_rl.algorithm.desired_kl = 0.01
_scratch_rl.actor.distribution_cfg.update(init_std=0.5, std_range=(0.08, 0.7))
for suffix, progress in (("", False), ("-Progress", True)):
    register_mjlab_task(
        task_id=f"Mjlab-Goalkeeper-Scratch{suffix}-Flat-DA-Booster-K1",
        env_cfg=goalkeeper_scratch_env_cfg(progress=progress),
        play_env_cfg=goalkeeper_scratch_env_cfg(play=True, progress=progress),
        rl_cfg=_scratch_rl,
        runner_cls=GoalkeeperOnPolicyRunner,
    )
