"""Pure-python parts of the video renderer (no Isaac Sim, no torch): episode selection, prediction schedule, wind direction, camera basis."""
import math

import numpy as np

from physiworld_uav.visualization.render_video import (compass, model_name, order_templates, position_error, prediction_at, select_rows, view_basis,
                                                       wind_direction, wind_speed_of_row)


def _row(eid, role, template, speed=0.0, direction=(1.0, 0.0, 0.0), replay_of=None):
    return {"episode_id": eid, "split_role": role, "scenario_template": template, "replay_of": replay_of,
            "wind": {"spec": {"steady": {"enabled": speed > 0, "speed_mps": speed, "direction": list(direction)}}}}


def test_select_rows_groups_and_spreads_over_wind_speed():
    rows = [_row(f"a{i}", "test_ood_magnitude", "circle", speed=6.3 + 0.3 * i) for i in range(7)]
    rows += [_row("b0", "test_ood_gust", "hover", speed=1.0), _row("id0", "test_id", "hover", speed=1.0), _row("rp", "test_ood_magnitude", "circle", 7.0, replay_of="a0")]
    by_key = select_rows(rows, ["test_ood_magnitude", "test_ood_gust"], per_template=2)
    assert set(by_key) == {("test_ood_magnitude", "circle"), ("test_ood_gust", "hover")}       # ID role and replay siblings are excluded
    first_two = [r["episode_id"] for r in by_key[("test_ood_magnitude", "circle")][:2]]
    assert first_two == ["a0", "a6"]                                                            # lowest and highest wind speed
    one = select_rows(rows, ["test_ood_magnitude"], per_template=1)[("test_ood_magnitude", "circle")][0]["episode_id"]
    assert one == "a3"                                                                          # a single pick is the middle of the wind range


def test_select_rows_is_deterministic():
    rows = [_row(f"e{i}", "test_ood_direction", "hover", speed=1.0 + (i % 3)) for i in range(9)]
    a = select_rows(rows, ["test_ood_direction"], 2); b = select_rows(list(reversed(rows)), ["test_ood_direction"], 2)
    assert [r["episode_id"] for r in a[("test_ood_direction", "hover")]] == [r["episode_id"] for r in b[("test_ood_direction", "hover")]]


def test_prediction_schedule_follows_windows():
    T, H = 61, 20
    truth = np.zeros((T, 13)); truth[:, 0] = np.arange(T)
    starts = np.array([10, 30]); preds = np.zeros((2, H, 13))
    preds[0, :, 0] = 10 + np.arange(1, H + 1) + 0.5                       # window 0: truth + 0.5 m
    preds[1, :, 0] = 30 + np.arange(1, H + 1) - 1.0
    assert prediction_at(5, starts, preds, truth, H) is None             # before the first window
    st, w = prediction_at(10, starts, preds, truth, H); assert w == 0 and st[0] == 10      # window start: the true state
    st, w = prediction_at(15, starts, preds, truth, H); assert w == 0 and st[0] == 15.5     # 5 steps into the window
    st, w = prediction_at(30, starts, preds, truth, H); assert w == 1 and st[0] == 30       # next window restarts from the truth
    assert position_error(15, starts, preds, truth, H) == 0.5
    assert abs(position_error(45, starts, preds, truth, H) - 1.0) < 1e-12
    assert prediction_at(51, starts, preds, truth, H) is None             # beyond the horizon of the last window
    assert position_error(5, starts, preds, truth, H) is None


def test_wind_direction_and_compass():
    sp, az, el = wind_direction(_row("x", "test_ood_magnitude", "circle", speed=8.0, direction=(-1.0, 0.1, 0.05)))
    assert sp == 8.0 and abs(az - math.degrees(math.atan2(0.1, -1.0)) % 360) < 1e-9 and 2.0 < el < 4.0
    assert compass(az) == "W" and compass(0) == "E" and compass(90) == "N" and compass(225) == "SW"
    assert wind_direction(_row("y", "test_id", "hover")) == (0.0, 0.0, 0.0)
    assert wind_speed_of_row(_row("z", "test_id", "hover", speed=3.0)) == 3.0


def test_model_name_strips_run_prefixes():
    assert model_name("b3=outputs/x/best.pt") == "b3" and model_name("kv_v07_b2_s0=a.pt") == "b2" and model_name("b1_kv") == "b1_kv"


def test_view_basis_is_orthonormal_and_has_up_positive():
    el, az = math.radians(50), math.radians(225)
    tgt = np.array([0.0, 0.0, 1.5]); eye = tgt + 3.0 * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right, up = view_basis(eye, tgt)
    assert abs(np.linalg.norm(right) - 1) < 1e-9 and abs(np.linalg.norm(up) - 1) < 1e-9 and abs(np.dot(right, up)) < 1e-9
    assert up[2] > 0 and abs(right[2]) < 1e-9                              # world +z appears upwards on the screen; the horizon is level
    assert right[0] > 0                                                    # looking north-east from the south-west: east is to the right


def test_order_templates_puts_moving_scenarios_first_and_hover_last():
    rows = [_row(f"{t}{i}", role, t, speed=5.0 + i) for role, ts in {"test_ood_magnitude": ["hover", "translation", "accel_decel", "circle"],
                                                                      "test_ood_direction": ["hover", "translation"],
                                                                      "test_ood_trajectory": ["figure_eight", "helix"]}.items() for t in ts for i in range(2)]
    by_key = select_rows(rows, ["test_ood_magnitude", "test_ood_direction", "test_ood_trajectory"], 1)
    keys = order_templates(by_key, ["test_ood_magnitude", "test_ood_direction", "test_ood_trajectory"])
    by_role = {r: [t for rr, t in keys if rr == r] for r in ("test_ood_magnitude", "test_ood_direction", "test_ood_trajectory")}
    assert by_role["test_ood_magnitude"] == ["circle", "translation", "accel_decel", "hover"]
    assert by_role["test_ood_direction"] == ["translation", "hover"]
    assert by_role["test_ood_trajectory"] == ["helix", "figure_eight"]
