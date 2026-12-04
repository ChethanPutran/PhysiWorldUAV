"""The former scripts/ tools, now modules under src/: import, CLI help and the pure logic."""
import importlib

import pytest
import torch

MODULES = ["experiments.until_complete", "experiments.sweep", "experiments.stop_after_episode", "experiments.watch_generation",
           "evaluation.sweep_summary", "evaluation.constant_velocity", "training.estimate", "training.resource_sampler"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    assert importlib.import_module(f"physiworld_uav.{name}")


def test_constant_velocity_extrapolates_position_only():
    from physiworld_uav.evaluation.constant_velocity import ConstVel
    s = torch.zeros(2, 10, 13)
    s[:, -1, 0:3] = torch.tensor([1.0, 2.0, 3.0])
    s[:, -1, 3:6] = torch.tensor([1.0, 0.0, -1.0])
    out = ConstVel(0.02).predict({"state_history": s}, horizon=5)
    assert out.shape == (2, 5, 13)
    torch.testing.assert_close(out[0, 4, 0:3], torch.tensor([1.1, 2.0, 2.9]))
    torch.testing.assert_close(out[:, :, 3:6], s[:, -1:, 3:6].expand(2, 5, 3))


def test_until_complete_index_status(tmp_path, monkeypatch):
    import json
    from physiworld_uav.experiments import until_complete as uc
    monkeypatch.setattr(uc, "compose", lambda o: {})
    monkeypatch.setattr(uc, "to_plain", lambda c: c)
    monkeypatch.setattr(uc, "dataset_dir", lambda c: tmp_path)
    assert uc.index_status([]) == ("noindex", 0, 0)
    (tmp_path / "index.json").write_text(json.dumps({"complete": False, "n_written": 3, "n_planned": 10}))
    assert uc.index_status([]) == ("incomplete", 3, 10)
    (tmp_path / "index.json").write_text(json.dumps({"complete": True, "n_written": 10, "n_planned": 10}))
    assert uc.index_status([])[0] == "complete"
