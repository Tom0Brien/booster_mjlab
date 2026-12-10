"""Goalkeeper task registration.

* ``Mjlab-Goalkeeper-Flat-DA-Booster-K1``: with left/right mirror augmentation, as the walk
  policy was trained (recommended).
* ``Mjlab-Goalkeeper-Flat-Booster-K1``: without augmentation.
"""

from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.tasks.goalkeeper.rl import GoalkeeperOnPolicyRunner

from .env_cfgs import goalkeeper_env_cfg
from .rl_cfg import goalkeeper_runner_cfg

for suffix, symmetric in (("", False), ("-DA", True)):
    register_mjlab_task(
        task_id=f"Mjlab-Goalkeeper-Flat{suffix}-Booster-K1",
        env_cfg=goalkeeper_env_cfg(),
        play_env_cfg=goalkeeper_env_cfg(play=True),
        rl_cfg=goalkeeper_runner_cfg(symmetric=symmetric),
        runner_cls=GoalkeeperOnPolicyRunner,
    )
