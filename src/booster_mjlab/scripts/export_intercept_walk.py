"""Wrap the released K1 walk ONNX in a goalkeeper-compatible intercept controller."""

import argparse
import io
import json
from pathlib import Path

import onnx
import torch
from onnx import compose

from booster_mjlab.tasks.goalkeeper.intercept import (
    DEFAULT_STRAFE_SPEED,
    intercept_command,
)
from booster_mjlab.tasks.goalkeeper.mdp.symmetry import ACTOR_BLOCKS, ACTOR_DIM


class WalkInput(torch.nn.Module):
    def __init__(self, max_speed: float = DEFAULT_STRAFE_SPEED):
        super().__init__()
        self.max_speed = max_speed

    def forward(self, obs):
        return torch.cat((obs[:, :72], intercept_command(obs, self.max_speed)), dim=1)


def export(walk: Path, output: Path, max_speed: float = DEFAULT_STRAFE_SPEED) -> None:
    if not 0.0 < max_speed < float("inf"):
        raise ValueError("Strafe speed must be positive and finite")
    model = onnx.load(walk)
    shape = model.graph.input[0].type.tensor_type.shape.dim
    if [dim.dim_value for dim in shape] != [1, 75]:
        raise ValueError("Expected the 75-input K1 velocity policy")
    opset = next(entry.version for entry in model.opset_import if not entry.domain)
    buffer = io.BytesIO()
    torch.onnx.export(
        WalkInput(max_speed),
        torch.zeros(1, ACTOR_DIM),
        buffer,
        opset_version=opset,
        input_names=["obs"],
        output_names=["walk_input"],
        dynamo=False,
    )
    adapter = onnx.load_model_from_string(buffer.getvalue())
    gait = compose.add_prefix_graph(model.graph, "walk/", rename_outputs=False)
    model.graph.CopyFrom(
        compose.merge_graphs(
            adapter.graph,
            gait,
            io_map=[("walk_input", gait.input[0].name)],
            inputs=["obs"],
            outputs=["actions"],
        )
    )
    layout = [{"name": name, "size": size} for name, size, _ in ACTOR_BLOCKS]
    metadata = {prop.key: prop.value for prop in model.metadata_props}
    metadata["observation_names"] = ",".join(term["name"] for term in layout)
    # The two added observation terms use the same per-term defaults as command.
    for key in metadata:
        if key.startswith("observation_terms_"):
            default = metadata[key].split(",")[-1]
            metadata[key] += f",{default},{default}"
    metadata["goalkeeper_obs_layout"] = json.dumps(layout)
    metadata["source_walk"] = walk.name
    metadata["max_strafe_speed_m_s"] = str(max_speed)
    metadata["command_names"] = "shot"
    onnx.helper.set_model_props(model, metadata)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--intercept-speed", type=float, default=DEFAULT_STRAFE_SPEED)
    args = parser.parse_args()
    export(args.walk, args.output, args.intercept_speed)
