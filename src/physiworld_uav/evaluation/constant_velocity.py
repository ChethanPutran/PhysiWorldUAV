"""Sanity baseline: constant-velocity extrapolation (zero acceleration), evaluated exactly like B0/B1 on the v0.6 roles.

    python -m physiworld_uav.evaluation.constant_velocity --dataset data/datasets/physiworld_pilot_v0.6.0 --out outputs/eval/constant_velocity_v06.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from physiworld_uav.data.dataset import ModelReadyDataset
from physiworld_uav.data.dataset_builder import BuilderConfig, dataset_sim, load_model_episodes
from physiworld_uav.data.noise import ImuNoise
from physiworld_uav.evaluation.evaluator import evaluate
from physiworld_uav.evaluation.run import ROLE_GROUPS

ROLES = ["val_id", "test_id", "test_ood_magnitude", "test_ood_direction", "test_ood_temporal", "test_ood_gust", "test_ood_physics",
         "test_ood_trajectory"]


class ConstVel(nn.Module):
    name = "cv"

    def __init__(self, dt: float) -> None:
        super().__init__()
        self.dt = dt

    def predict(self, batch, horizon, initial_state="given", anchor=None):
        s = batch["state_history"][:, -1]
        out = s[:, None, :].repeat(1, horizon, 1).clone()
        t = (torch.arange(1, horizon + 1, dtype=s.dtype) * self.dt)[None, :, None]
        out[..., 0:3] = s[:, None, 0:3] + s[:, None, 3:6] * t
        return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/physiworld_pilot_v0.6.0"))
    ap.add_argument("--out", type=Path, default=Path("outputs/eval/constant_velocity_v06.json"))
    ap.add_argument("--horizon", type=int, default=20)
    a = ap.parse_args(argv)
    ds = a.dataset
    sim = dataset_sim(ds)
    bcfg = BuilderConfig(decimation=sim["control_decimation"], history=10, horizon=a.horizon, obs_mode="instant")
    res = {}
    for role in ROLES:
        eps = load_model_episodes(ds, bcfg, roles=ROLE_GROUPS.get(role, [role]))
        r = evaluate(ConstVel(sim["model_dt"]), ModelReadyDataset(eps, bcfg, transform=ImuNoise("nominal", 777)), horizon=a.horizon,
                     device=torch.device("cpu"), initial_state="given", ks=[1, 5, 10, 20])
        res[role] = r["pos_rmse_m"]["20"]
        print(role, "%.4f" % r["pos_rmse_m"]["20"], "k=1 %.5f" % r["pos_rmse_m"]["1"], flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
