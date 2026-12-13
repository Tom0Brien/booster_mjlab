"""Export a goalkeeper checkpoint to the ONNX that NUbots ``skill::Keep`` loads.

    uv run python -m booster_mjlab.scripts.export_goalkeeper_onnx <model_N.pt> <out.onnx>

The graph is the stock booster_mjlab export (input ``obs`` [1, 88] with the normaliser baked in,
output ``actions`` [1, 22]) plus the stock metadata. One extra metadata key,
``goalkeeper_obs_layout``, records the actor layout so deployment can check it at load time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import onnx
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import booster_mjlab.tasks  # noqa: F401  (registers the tasks)
from booster_mjlab.rl.exporter_utils import attach_base_metadata
from booster_mjlab.tasks.goalkeeper.mdp.symmetry import ACTOR_BLOCKS

TASK = "Mjlab-Goalkeeper-Flat-DA-Booster-K1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = 1
    agent_cfg = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(TASK)(wrapped, asdict(agent_cfg), device=args.device)
    runner.load(
        str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device
    )

    with tempfile.TemporaryDirectory() as tmp:
        runner.export_policy_to_onnx(tmp, "policy.onnx")
        path = Path(tmp) / "policy.onnx"
        attach_base_metadata(env, str(path))
        model = onnx.load(str(path))
        layout = [{"name": n, "size": s} for n, s, _ in ACTOR_BLOCKS]
        entry = model.metadata_props.add()
        entry.key = "goalkeeper_obs_layout"
        entry.value = json.dumps(layout)
        entry = model.metadata_props.add()
        entry.key = "source_checkpoint"
        entry.value = str(args.checkpoint)
        onnx.save(model, str(path))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, args.out)

    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    print(f"[export] {args.checkpoint} -> {args.out}  obs {dims}")
    env.close()


if __name__ == "__main__":
    main()
