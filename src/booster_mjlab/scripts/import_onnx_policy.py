"""Turn an exported booster_mjlab policy (ONNX) back into an rsl_rl actor checkpoint.

The NUbots walk ships only as ONNX (``NUbots/module/skill/Walk/data/k1_walk_mjlab.onnx``). Its
graph is the rsl_rl export::

    obs -> (obs - obs_normalizer._mean) / (std + eps) -> [Gemm, Elu] x 3 -> Gemm -> actions

so every weight can be copied back into an rsl_rl ``MLPModel`` by name. ``--extra-obs N``
appends ``N`` inputs whose first-layer weights are zero and whose normaliser is (mean 0, std 1):
the widened actor reproduces the original exactly, whatever those inputs are. The importer
checks this against onnxruntime and refuses to write a checkpoint that does not match.

The ONNX holds no action std and no critic. The std is set from ``--init-std`` and the critic
is trained from scratch (the goalkeeper runner warms it up with the actor frozen). The
normaliser count is set very high so rsl_rl's running update keeps the imported statistics.

The source may also be an rsl_rl ``.pt`` checkpoint (e.g. the original W&B checkpoint, which
also carries the exact std); its actor input is widened the same way.

Usage::

    uv run python -m booster_mjlab.scripts.import_onnx_policy \\
        path/to/k1_walk_mjlab.onnx checkpoints/walk_gk_init.pt --extra-obs 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

RSL_EPS = 1e-2  # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)
FROZEN_COUNT = 10**15
_ACTIVATIONS = {"Elu": "elu", "Relu": "relu", "Tanh": "tanh", "Selu": "selu"}


def read_onnx(path: str | Path) -> tuple[dict[str, np.ndarray], str]:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    weights = {
        t.name: numpy_helper.to_array(t).astype(np.float32)
        for t in model.graph.initializer
    }
    ops = [n.op_type for n in model.graph.node]
    acts = {op for op in ops if op not in ("Sub", "Div", "Gemm")}
    if (
        ops[:2] != ["Sub", "Div"]
        or len(acts) != 1
        or next(iter(acts)) not in _ACTIVATIONS
    ):
        raise ValueError(f"Not an rsl_rl MLP export with input normalisation: {ops}")
    div = next(n for n in model.graph.node if n.op_type == "Div")
    weights["obs_normalizer._std_plus_eps"] = weights[div.input[1]]
    return weights, _ACTIVATIONS[next(iter(acts))]


def build_actor_state(
    weights: dict[str, np.ndarray], extra_obs: int, init_std: float
) -> tuple[dict[str, torch.Tensor], dict]:
    layer_ids = sorted(
        int(k.split(".")[1])
        for k in weights
        if k.startswith("mlp.") and k.endswith(".weight")
    )
    w0 = weights[f"mlp.{layer_ids[0]}.weight"]
    base_dim = w0.shape[1]
    act_dim = weights[f"mlp.{layer_ids[-1]}.weight"].shape[0]
    hidden = [weights[f"mlp.{i}.weight"].shape[0] for i in layer_ids[:-1]]

    sd: dict[str, torch.Tensor] = {}
    for i in layer_ids:
        w = weights[f"mlp.{i}.weight"]
        if i == layer_ids[0]:
            w = np.concatenate(
                [w, np.zeros((w.shape[0], extra_obs), np.float32)], axis=1
            )
        sd[f"mlp.{i}.weight"] = torch.from_numpy(w)
        sd[f"mlp.{i}.bias"] = torch.from_numpy(weights[f"mlp.{i}.bias"])

    mean = np.concatenate(
        [
            weights["obs_normalizer._mean"].reshape(1, -1),
            np.zeros((1, extra_obs), np.float32),
        ],
        1,
    )
    std = weights["obs_normalizer._std_plus_eps"].reshape(1, -1) - RSL_EPS
    if np.any(std <= 0):
        raise ValueError(
            "Baked normaliser std is below rsl_rl's eps; cannot import exactly."
        )
    std = np.concatenate([std, np.full((1, extra_obs), 1.0 - RSL_EPS, np.float32)], 1)
    sd["obs_normalizer._mean"] = torch.from_numpy(mean)
    sd["obs_normalizer._std"] = torch.from_numpy(std)
    sd["obs_normalizer._var"] = torch.from_numpy(std**2)
    sd["obs_normalizer.count"] = torch.tensor(FROZEN_COUNT, dtype=torch.long)
    sd["distribution.std_param"] = torch.full((act_dim,), float(init_std))
    info = {
        "base_obs_dim": base_dim,
        "extra_obs_dim": extra_obs,
        "action_dim": act_dim,
        "hidden_dims": hidden,
    }
    return sd, info


def make_actor(obs_dim: int, act_dim: int, hidden: list[int], activation: str):
    from rsl_rl.models import MLPModel

    return MLPModel(
        TensorDict({"actor": torch.zeros(1, obs_dim)}, batch_size=[1]),
        {"actor": ["actor"]},
        "actor",
        act_dim,
        hidden_dims=tuple(hidden),
        activation=activation,
        obs_normalization=True,
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
            "init_std": 1.0,
        },
    )


def widen_pt(src: Path, extra_obs: int, init_std: float | None) -> dict:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    sd = dict(ckpt["actor_state_dict"])
    w0 = sd["mlp.0.weight"]
    sd["mlp.0.weight"] = torch.cat([w0, w0.new_zeros(w0.shape[0], extra_obs)], dim=1)
    for key, fill in (
        ("obs_normalizer._mean", 0.0),
        ("obs_normalizer._var", (1 - RSL_EPS) ** 2),
        ("obs_normalizer._std", 1.0 - RSL_EPS),
    ):
        v = sd[key]
        sd[key] = torch.cat([v, v.new_full((v.shape[0], extra_obs), fill)], dim=1)
    sd["obs_normalizer.count"] = torch.tensor(FROZEN_COUNT, dtype=torch.long)
    if init_std is not None:
        sd["distribution.std_param"] = torch.full_like(
            sd["distribution.std_param"], init_std
        )
    return {
        "actor_state_dict": sd,
        "iter": 0,
        "infos": {"source": str(src), "extra_obs_dim": extra_obs},
    }


def _onnx_runner(onnx_path: Path):
    """Return ``(input_dim, run)``: onnxruntime if installed, else onnx's evaluator."""
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        return int(inp.shape[1]), lambda x: sess.run(None, {inp.name: x})[0]
    except ImportError:
        import onnx
        from onnx.reference import ReferenceEvaluator

        model = onnx.load(str(onnx_path))
        inp = model.graph.input[0]
        dim = inp.type.tensor_type.shape.dim[1].dim_value
        evaluator = ReferenceEvaluator(model)
        return int(dim), lambda x: evaluator.run(None, {inp.name: x})[0]


def verify_against_onnx(actor, onnx_path: Path, extra_obs: int, n: int = 256) -> float:
    base_dim, run = _onnx_runner(onnx_path)
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((n, base_dim)).astype(np.float32)
    ref = np.concatenate([run(obs[i : i + 1]) for i in range(n)])
    extra = rng.standard_normal((n, extra_obs)).astype(np.float32) * 3.0
    x = torch.from_numpy(np.concatenate([obs, extra], 1))
    actor.eval()
    with torch.no_grad():
        out = actor(TensorDict({"actor": x}, batch_size=[n])).numpy()
    return float(np.abs(out - ref).max())


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "src", type=Path, help="Exported policy (.onnx) or rsl_rl checkpoint (.pt)"
    )
    p.add_argument("out", type=Path, help="Checkpoint for --agent.init-checkpoint")
    p.add_argument(
        "--extra-obs",
        type=int,
        default=0,
        help="Inputs appended after the original ones",
    )
    p.add_argument(
        "--init-std",
        type=float,
        default=None,
        help="Action std (default 0.2 for ONNX; kept for .pt)",
    )
    p.add_argument(
        "--reference-onnx",
        type=Path,
        default=None,
        help="With a .pt source: ONNX to verify against",
    )
    args = p.parse_args()

    if args.src.suffix == ".pt":
        ckpt = widen_pt(args.src, args.extra_obs, args.init_std)
        onnx_ref = args.reference_onnx
    else:
        weights, activation = read_onnx(args.src)
        sd, info = build_actor_state(
            weights, args.extra_obs, 0.2 if args.init_std is None else args.init_std
        )
        ckpt = {
            "actor_state_dict": sd,
            "iter": 0,
            "infos": {"source": str(args.src), "activation": activation, **info},
        }
        onnx_ref = args.src

    if onnx_ref is not None:
        sd = ckpt["actor_state_dict"]
        hidden = [
            sd[k].shape[0]
            for k in sorted(sd)
            if k.startswith("mlp.") and k.endswith(".weight")
        ][:-1]
        act_dim = sd["distribution.std_param"].shape[0]
        weights, activation = read_onnx(onnx_ref)
        actor = make_actor(sd["mlp.0.weight"].shape[1], act_dim, hidden, activation)
        actor.load_state_dict(sd)
        err = verify_against_onnx(actor, onnx_ref, args.extra_obs)
        print(
            f"[import] max |actor - onnx| over random inputs (extra inputs random too) = {err:.2e}"
        )
        if err > 1e-4:
            raise SystemExit(
                "Imported actor does not reproduce the ONNX policy; not writing."
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"[import] wrote {args.out}")


if __name__ == "__main__":
    main()
