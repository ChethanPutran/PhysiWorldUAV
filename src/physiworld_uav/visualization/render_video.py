"""Annotated videos of open-loop predictions next to the real Isaac Sim run (run INSIDE the container; Isaac Sim, torch, h5py).

    python -m physiworld_uav.visualization render-video --dataset data/datasets/<v7> \\
        --models b1_kv b2=outputs/experiments/kv_v07_b2_s0/checkpoints/best.pt b3=outputs/experiments/kv_v07_b3_s0/checkpoints/best.pt \\
        --roles test_ood_magnitude test_ood_direction --per-template 1 --out outputs/video/ood_demo \\
        --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0 --/physics/cudaDevice=0

What it does, for every selected manifest row (an OOD evaluation episode; ``--per-template`` episodes of each scenario template and role,
spread over the wind speed, or the rows of ``--manifest <subset.jsonl>``):

1. every model predicts the episode open loop: 1 s rollouts started from the true state every second (the same windows as the evaluation);
2. the episode is re-run in Isaac Sim from its manifest row (the real simulation, with the episode's wind and vehicle; the result is checked
   against the stored episode), and a camera follows the vehicle;
3. each model's prediction is drawn in the same scene as a coloured ghost quadrotor and a path of the current rollout, next to the real vehicle;
4. an overlay adds episode, wind, a legend, the running position error of every model, and the video is written to ``<out>/<episode>.mp4``.

The selected rows are written to ``<out>/selection.jsonl`` (a manifest subset that ``--manifest`` accepts later), the check of the replay to
``<out>/render_log.json``. Rendering needs Kit's own GPU selection: do NOT set CUDA_VISIBLE_DEVICES (it breaks the RTX renderer) and pass
the three ``--/...`` flags above (they are forwarded to Kit) to keep the job on one GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

OOD_ROLES = ("test_ood_magnitude", "test_ood_direction", "test_ood_temporal", "test_ood_gust", "test_ood_physics", "test_ood_trajectory")
# deck palette (blue = baseline, green = proposed, teal = secondary, grey = reference, navy = oracle); unknown models cycle through EXTRA
MODEL_COLOURS = {"b1": "#8A98A5", "b1_kv": "#8A98A5", "b2": "#2F6DB5", "b3": "#2E8B57", "b4_rw": "#1F8A8A", "b4": "#5BB5C6", "b5a": "#7B6FA6",
                 "b5b": "#A58BC4", "b6a_future_kv": "#0B1F33", "b6b_future": "#0B1F33", "b6b_current": "#3A4B5C"}
EXTRA = ["#D0709A", "#8C6D46", "#5B6B7A", "#B0A060"]
LABELS = {"b1": "B1 physics only", "b1_kv": "B1 physics only", "b2": "B2 no prior", "b3": "B3 proposed", "b4_rw": "B4 (B3 width)", "b4": "B4",
          "b5a": "B5a learned field", "b5b": "B5b exact kinematics", "b6a_future_kv": "B6a oracle", "b6b_future": "B6b oracle", "b6b_current": "B6b oracle (current)"}


def model_name(spec: str) -> str:
    """'b3=path/best.pt' -> 'b3' (the part before '=', stripped of a run prefix such as kv_v07_ / _s0 when it names a known model)."""
    name = spec.partition("=")[0]
    for pre in ("kv_v07_", "st_v07_", "kv_", "st_"):
        if name.startswith(pre):
            name = name[len(pre):]
    if name.endswith("_s0"):
        name = name[:-3]
    return name


def colour_of(name: str, i: int) -> str:
    return MODEL_COLOURS.get(name) or EXTRA[i % len(EXTRA)]


# ------------------------------------------------------------------------------------------------ selection (pure python)
def wind_speed_of_row(row: dict[str, Any]) -> float:
    st = ((row.get("wind") or {}).get("spec") or {}).get("steady") or {}
    return float(st.get("speed_mps", 0.0)) if st.get("enabled", False) else 0.0


def wind_direction(row: dict[str, Any]) -> tuple[float, float, float]:
    """(speed [m/s], azimuth [deg, from +x (east) towards +y (north)], elevation [deg above the horizon]) of the steady wind of a manifest row."""
    st = ((row.get("wind") or {}).get("spec") or {}).get("steady") or {}
    if not st.get("enabled", False) or float(st.get("speed_mps", 0.0)) <= 0.0:
        return 0.0, 0.0, 0.0
    d = np.asarray(st["direction"], dtype=float); d = d / np.linalg.norm(d)
    return float(st["speed_mps"]), float(np.degrees(np.arctan2(d[1], d[0])) % 360.0), float(np.degrees(np.arcsin(np.clip(d[2], -1.0, 1.0))))


def compass(az_deg: float) -> str:
    """8-point compass name of an azimuth measured from east (+x) towards north (+y), i.e. the ENU convention of the dataset."""
    names = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    return names[int(round(az_deg / 45.0)) % 8]


def select_rows(rows: Sequence[dict[str, Any]], roles: Sequence[str], per_template: int) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Candidates per (role, scenario template), ordered so that taking the first ``per_template`` spreads the picks over the wind speed
    (lowest, highest, then evenly between; deterministic). Excludes replay (Mode B) siblings and physics-validation episodes."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if r["split_role"] not in roles or r.get("replay_of"):
            continue
        groups.setdefault((r["split_role"], str(r.get("scenario_template"))), []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: (wind_speed_of_row(r), r["episode_id"]))
        n = len(rs)
        k = min(max(per_template, 1), n)
        pos = [0, n - 1] if (per_template >= 2 and n >= 2) else [n // 2]
        order = []
        for p in pos + [int(round(x)) for x in np.linspace(0, n - 1, k + 2)[1:-1]] + list(range(n)):
            if rs[p] not in order:
                order.append(rs[p])
        out[key] = order
    return out


PREFERRED_TEMPLATES = ("circle", "translation", "helix", "figure_eight", "line", "accel_decel", "hover")


def order_templates(by_key: dict[tuple[str, str], list[dict[str, Any]]], roles: Sequence[str], prefer: Sequence[str] = PREFERRED_TEMPLATES) -> list[tuple[str, str]]:
    """(role, template) keys of every role, moving scenarios first (``prefer`` order, then alphabetical), so that the first ``n`` of a role are its
    ``n`` most informative distinct templates (hover last)."""
    rank = {t: i for i, t in enumerate(prefer)}
    keys = []
    for role in roles:
        ks = [k for k in by_key if k[0] == role]
        keys += sorted(ks, key=lambda k: (rank.get(k[1], len(rank)), k[1]))
    return keys


# ------------------------------------------------------------------------------------------------ prediction schedule (pure numpy)
def prediction_at(i: int, starts: np.ndarray, preds: np.ndarray, truth: np.ndarray, horizon: int) -> tuple[np.ndarray, int] | None:
    """State to draw for model index ``i`` (50 ms steps): None before the first window, the true state at a window start, otherwise
    the prediction ``i - start`` steps into the window. ``preds`` (W, H, 13), ``truth`` (T, 13). Returns (state, window index)."""
    w = int(np.searchsorted(starts, i, side="right") - 1)
    if w < 0:
        return None
    k = i - int(starts[w])
    if k == 0:
        return truth[i], w
    if k > horizon:
        return None
    return preds[w, k - 1], w


def position_error(i: int, starts: np.ndarray, preds: np.ndarray, truth: np.ndarray, horizon: int) -> float | None:
    p = prediction_at(i, starts, preds, truth, horizon)
    return None if p is None else float(np.linalg.norm(p[0][:3] - truth[i, :3]))


# ------------------------------------------------------------------------------------------------ predictions (torch)
def load_one(dataset: Path, episode_id: str, bcfg, roles):
    """Model-ready episode of one id, or None when it is not eligible (excluded from model-ready data)."""
    from physiworld_uav.data.dataset_builder import _eligible, load_index, to_model_episode
    from physiworld_uav.data.writer import read_episode
    where = {r["episode_id"]: r["shard"] for r in load_index(dataset)["episodes"]}
    arrays, meta = read_episode(dataset / where[episode_id], episode_id)
    return to_model_episode(arrays, meta, bcfg) if _eligible(meta, bcfg, roles) else None


@np.errstate(all="ignore")
def predict_all(dataset: Path, specs: Sequence[str], rows_by_key: dict, per_template: int, device_name: str = "auto", role_quota: int | None = None):
    """Loads the models and returns [(row, episode, {model: (starts, preds[W,H,13])})] for up to ``per_template`` eligible rows per key."""
    import torch
    from physiworld_uav.data.dataset import ModelReadyDataset
    from physiworld_uav.data.dataset_builder import BuilderConfig, dataset_decimation
    from physiworld_uav.data.noise import ImuNoise
    from physiworld_uav.evaluation.run import common_window, load_model
    from physiworld_uav.models.world_model import set_phi_noise
    from physiworld_uav.training.trainer import pick_device

    dev = pick_device(device_name)
    loaded = [load_model(s, dataset, dev) for s in specs]
    win = common_window([w for _, _, w in loaded], None)
    bcfg = BuilderConfig(decimation=dataset_decimation(dataset), history=win["history"], horizon=20, obs_mode=win["obs_mode"])
    horizon = 20
    out = []; per_role: dict[str, int] = {}
    for key, cands in rows_by_key.items():
        if role_quota is not None and per_role.get(key[0], 0) >= role_quota:
            continue                                                   # this OOD axis already has its episodes
        got = 0
        for row in cands:
            if got >= per_template:
                break
            ep = load_one(dataset, row["episode_id"], bcfg, [row["split_role"]])
            if ep is None:
                continue
            preds = {}
            for (name, model, _), spec in zip(loaded, specs):
                set_phi_noise(model, "nominal")
                d = ModelReadyDataset([ep], bcfg, transform=ImuNoise("nominal", 777), oracle=getattr(model, "needs_oracle", False))
                idx = [i for i in range(len(d)) if d.window(i)[0] is ep][::horizon]
                batch = torch.utils.data.default_collate([d[i] for i in idx])
                batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
                model.eval().to(dev)
                with torch.no_grad():
                    pr = model.predict(batch, horizon, "given").cpu().numpy()
                preds[model_name(spec)] = (np.array([d.window(i)[1] for i in idx]), pr)
            out.append((row, ep, preds)); got += 1; per_role[key[0]] = per_role.get(key[0], 0) + 1
            print(f"predicted {row['episode_id']} ({key[0]}, {key[1]}) with {', '.join(preds)}", flush=True)
    return out, horizon


def view_basis(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(right, up) unit vectors of a camera at ``eye`` looking at ``target`` with world +z up (ENU)."""
    f = np.asarray(target, float) - np.asarray(eye, float); f /= np.linalg.norm(f)
    right = np.cross(f, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    return right, np.cross(right, f)


# ------------------------------------------------------------------------------------------------ overlay (PIL) and encoding
def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    import matplotlib.font_manager as fm
    for fam in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            return ImageFont.truetype(fm.findfont(fm.FontProperties(family=fam, weight="bold" if bold else "normal"), fallback_to_default=False), size)
        except Exception:
            continue
    return ImageFont.load_default()


def annotate(frame: np.ndarray, *, title: str, subtitle: str, wind: tuple[float, float, float], t: float, t_total: float,
             rows: list[tuple[str, str, float | None]], footer: str, basis: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Overlay: title and wind (top left), legend with the running position error per model (top right), time bar and note (bottom)."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame[..., :3].astype(np.uint8)); W, H = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    f1, f2, f3 = _font(max(18, H // 36), True), _font(max(15, H // 46)), _font(max(14, H // 50))
    d.rounded_rectangle([14, 14, 14 + int(W * 0.46), 14 + int(H * 0.15)], 10, fill=(255, 255, 255, 215))
    d.text((28, 22), title, font=f1, fill=(11, 31, 51, 255)); d.text((28, 22 + int(H * 0.052)), subtitle, font=f2, fill=(31, 45, 61, 255))
    wtxt = "no wind" if wind[0] <= 0 else f"wind {wind[0]:.1f} m/s blowing toward azimuth {wind[1]:.0f}° ({compass(wind[1])}) · elevation {wind[2]:+.0f}°"
    d.text((28, 22 + int(H * 0.098)), wtxt, font=f2, fill=(160, 100, 0, 255))
    lw = int(W * 0.30); lh = int(H * 0.055) * (len(rows) + 1) + 20; x0 = W - lw - 14
    d.rounded_rectangle([x0, 14, W - 14, 14 + lh], 10, fill=(255, 255, 255, 215))
    d.text((x0 + 14, 22), "position error now [m]", font=f3, fill=(31, 45, 61, 255))
    y = 22 + int(H * 0.055)
    for label, colour, err in rows:
        d.rectangle([x0 + 14, y + 4, x0 + 34, y + 22], fill=colour)
        d.text((x0 + 44, y), label, font=f3, fill=(11, 31, 51, 255))
        d.text((W - 14 - int(W * 0.07), y), "-" if err is None else f"{err:.2f}", font=f3, fill=(11, 31, 51, 255))
        y += int(H * 0.055)
    by = H - int(H * 0.085)
    d.rounded_rectangle([14, by, W - 14, H - 14], 10, fill=(255, 255, 255, 215))
    d.text((28, by + 8), footer, font=f3, fill=(31, 45, 61, 255))
    if basis is not None:                                   # world axes (ENU), drawn from the camera orientation, bottom left above the note
        right, up = basis; gs = int(H * 0.27); gh = int(gs * 0.78); gx0, gy0 = 14, by - gh - 10
        d.rounded_rectangle([gx0, gy0, gx0 + gs, gy0 + gh], 10, fill=(255, 255, 255, 200))
        ox, oy, L = gx0 + gs * 0.54, gy0 + gh * 0.78, gs * 0.28
        axes = [("x east", np.array([1.0, 0, 0]), (176, 65, 62, 255)), ("y north", np.array([0, 1.0, 0]), (46, 139, 87, 255)), ("z up", np.array([0, 0, 1.0]), (47, 109, 181, 255))]
        for lab, v, col in sorted(axes, key=lambda a: float(np.dot(np.cross(right, up), a[1]))):      # far axes first
            sx, sy = float(np.dot(v, right)), -float(np.dot(v, up)); ex, ey = ox + L * sx, oy + L * sy
            d.line([ox, oy, ex, ey], fill=col, width=4)
            ang = math.atan2(ey - oy, ex - ox); hl = 11
            d.polygon([(ex, ey), (ex - hl * math.cos(ang - 0.45), ey - hl * math.sin(ang - 0.45)), (ex - hl * math.cos(ang + 0.45), ey - hl * math.sin(ang + 0.45))], fill=col)
            anchor = "lm" if sx > 0.3 else ("rm" if sx < -0.3 else ("mb" if sy < 0 else "mt"))
            d.text((ex + (6 if sx > 0.3 else (-6 if sx < -0.3 else 0)), ey + (-6 if (-0.3 <= sx <= 0.3 and sy < 0) else (6 if -0.3 <= sx <= 0.3 else 0))), lab, font=f3, fill=col, anchor=anchor)
        d.text((gx0 + 8, gy0 + 4), "world frame (ENU)", font=_font(max(12, H // 60)), fill=(31, 45, 61, 255))
    bx0, bx1, byy = 28, W - 28, H - 30
    d.rectangle([bx0, byy, bx1, byy + 6], fill=(213, 221, 227, 255)); d.rectangle([bx0, byy, bx0 + int((bx1 - bx0) * t / max(t_total, 1e-9)), byy + 6], fill=(47, 109, 181, 255))
    d.text((bx1 - 90, by + 8), f"t = {t:4.1f} s", font=f3, fill=(11, 31, 51, 255))
    return np.asarray(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))


def encode_video(frames_dir: Path, out: Path, fps: float) -> None:
    import imageio.v2 as imageio
    files = sorted(frames_dir.glob("*.png"))
    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p") as w:
        for f in files:
            w.append_data(imageio.imread(f))


# ------------------------------------------------------------------------------------------------ Isaac Sim scene (ghosts, camera, capture)
class Scene:
    """Ghost quadrotors, prediction paths, wind arrow and follow camera in the running Isaac stage."""

    def __init__(self, names: list[str], colours: list[str], size: tuple[int, int], camera: str = "iso", cam_elev: float = 50.0, cam_az: float = 225.0, cam_dist: float = 3.0) -> None:
        import omni.kit.app
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, Vt
        mgr = omni.kit.app.get_app().get_extension_manager()
        mgr.set_extension_enabled_immediate("omni.replicator.core", True); omni.kit.app.get_app().update()
        import omni.replicator.core as rep
        self.rep, self.Gf, self.UsdGeom, self.Vt, self.Sdf = rep, Gf, UsdGeom, Vt, Sdf
        self.stage = omni.usd.get_context().get_stage()
        self.names = names
        self.ghost: dict[str, Any] = {}; self.path: dict[str, Any] = {}; self.path_past: dict[str, Any] = {}; self.camera = camera; self.cam_elev, self.cam_az, self.cam_dist = cam_elev, cam_az, cam_dist
        UsdGeom.Xform.Define(self.stage, "/World/viz")
        for n, c in zip(names, colours):
            self.ghost[n] = self._make_ghost(f"/World/viz/ghost_{n}", c)
            self.path[n] = self._make_curve(f"/World/viz/path_{n}", c, 0.026)          # current 1 s prediction
            self.path_past[n] = self._make_curve(f"/World/viz/past_{n}", c, 0.010)     # earlier predictions, thinner
        self.truth_full = self._make_curve("/World/viz/truth_full", "#16202B", 0.008)     # the whole true path, visible from the start
        self.truth_path = self._make_curve("/World/viz/truth_path", "#000000", 0.030)     # the part flown so far
        self.arrow = self._make_arrow("/World/viz/wind", "#E0A030")
        cam = UsdGeom.Camera.Define(self.stage, "/World/viz/camera"); cam.CreateFocalLengthAttr(18.0); cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
        self.cam = cam; self.cam_path = "/World/viz/camera"
        rp = rep.create.render_product(self.cam_path, size)
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb"); self.ann.attach([rp]); self.size = size
        self._eye = None; self._tgt = None

    # -- geometry helpers
    @staticmethod
    def _rgb(hexc: str):
        h = hexc.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _colour(self, prim, hexc: str) -> None:
        """displayColor plus a UsdPreviewSurface with an emissive term, so the colour is not washed out by the scene lighting."""
        from pxr import UsdShade
        prim.CreateDisplayColorAttr([self.Gf.Vec3f(*self._rgb(hexc))])
        key = hexc.lstrip("#")
        if not hasattr(self, "_mats"):
            self._mats = {}
        if key not in self._mats:
            mat = UsdShade.Material.Define(self.stage, f"/World/viz/mat_{key}")
            sh = UsdShade.Shader.Define(self.stage, f"/World/viz/mat_{key}/shader"); sh.CreateIdAttr("UsdPreviewSurface")
            rgb = self.Gf.Vec3f(*self._rgb(hexc))
            sh.CreateInput("diffuseColor", self.Sdf.ValueTypeNames.Color3f).Set(self.Gf.Vec3f(0, 0, 0))
            sh.CreateInput("emissiveColor", self.Sdf.ValueTypeNames.Color3f).Set(rgb * 0.42)
            sh.CreateInput("roughness", self.Sdf.ValueTypeNames.Float).Set(0.9)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); self._mats[key] = mat
        UsdShade.MaterialBindingAPI(prim.GetPrim()).Bind(self._mats[key])

    def _make_ghost(self, path: str, hexc: str):
        """An imagined quadrotor: "+" arms and four rotor discs (Hummingbird layout, FLU body frame), in the colour of the model."""
        Gf, UsdGeom = self.Gf, self.UsdGeom
        root = UsdGeom.Xform.Define(self.stage, path)
        root.AddTranslateOp(); root.AddOrientOp()
        for k, (sx, sy) in enumerate(((0.50, 0.03), (0.03, 0.50))):
            arm = UsdGeom.Cube.Define(self.stage, f"{path}/arm{k}"); arm.AddScaleOp().Set(Gf.Vec3f(sx / 2, sy / 2, 0.012)); self._colour(arm, hexc)
        for k, (x, y) in enumerate(((0.20, 0), (-0.20, 0), (0, 0.20), (0, -0.20))):
            rot = UsdGeom.Cylinder.Define(self.stage, f"{path}/rotor{k}"); rot.CreateRadiusAttr(0.085); rot.CreateHeightAttr(0.01)
            rot.AddTranslateOp().Set(Gf.Vec3f(x, y, 0.02)); self._colour(rot, hexc)
        return root

    def _make_curve(self, path: str, hexc: str, width: float):
        c = self.UsdGeom.BasisCurves.Define(self.stage, path); c.CreateTypeAttr("linear"); c.CreateWrapAttr("nonperiodic")
        c.CreateCurveVertexCountsAttr(self.Vt.IntArray([2])); c.CreatePointsAttr(self.Vt.Vec3fArray([self.Gf.Vec3f(0, 0, -50), self.Gf.Vec3f(0, 0, -50.1)]))
        c.CreateWidthsAttr(self.Vt.FloatArray([width])); c.SetWidthsInterpolation("constant"); self._colour(c, hexc); return c

    def _make_arrow(self, path: str, hexc: str):
        UsdGeom, Gf = self.UsdGeom, self.Gf
        root = UsdGeom.Xform.Define(self.stage, path); root.AddTranslateOp(); root.AddOrientOp(); root.AddScaleOp()
        shaft = UsdGeom.Cylinder.Define(self.stage, f"{path}/shaft"); shaft.CreateRadiusAttr(0.012); shaft.CreateHeightAttr(1.0); shaft.CreateAxisAttr("X")
        shaft.AddTranslateOp().Set(Gf.Vec3f(0.5, 0, 0)); self._colour(shaft, hexc)
        head = UsdGeom.Cone.Define(self.stage, f"{path}/head"); head.CreateRadiusAttr(0.035); head.CreateHeightAttr(0.1); head.CreateAxisAttr("X")
        head.AddTranslateOp().Set(Gf.Vec3f(1.05, 0, 0)); self._colour(head, hexc)
        return root

    # -- per-frame updates
    def set_pose(self, xform, pos, quat_wxyz, visible: bool = True) -> None:
        Gf = self.Gf
        ops = xform.GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*map(float, pos))); ops[1].Set(Gf.Quatf(float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
        self.UsdGeom.Imageable(xform.GetPrim()).MakeVisible() if visible else self.UsdGeom.Imageable(xform.GetPrim()).MakeInvisible()

    def set_curve(self, curve, pts: np.ndarray) -> None:
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        if len(pts) < 2:
            pts = np.array([[0, 0, -50.0], [0, 0, -50.1]])
        curve.GetCurveVertexCountsAttr().Set(self.Vt.IntArray([len(pts)])); curve.GetPointsAttr().Set(self.Vt.Vec3fArray([self.Gf.Vec3f(*map(float, p)) for p in pts]))

    def set_segments(self, curve, segments: list[np.ndarray]) -> None:
        """One curve made of several polylines (a predicted path per 1 s window)."""
        segs = [np.asarray(g, dtype=float).reshape(-1, 3) for g in segments if len(g) >= 2]
        if not segs:
            segs = [np.array([[0, 0, -50.0], [0, 0, -50.1]])]
        curve.GetCurveVertexCountsAttr().Set(self.Vt.IntArray([len(g) for g in segs]))
        curve.GetPointsAttr().Set(self.Vt.Vec3fArray([self.Gf.Vec3f(*map(float, p)) for g in segs for p in g]))

    def set_wind(self, anchor: np.ndarray, wind_W: np.ndarray) -> None:
        s = float(np.linalg.norm(wind_W))
        ops = self.arrow.GetOrderedXformOps()
        if s < 0.05:
            self.UsdGeom.Imageable(self.arrow.GetPrim()).MakeInvisible(); return
        self.UsdGeom.Imageable(self.arrow.GetPrim()).MakeVisible()
        yaw = math.atan2(wind_W[1], wind_W[0]); el = math.atan2(wind_W[2], math.hypot(wind_W[0], wind_W[1])); ops[0].Set(self.Gf.Vec3d(*map(float, anchor)))
        cy, sy, ce, se = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(el / 2), math.sin(el / 2)      # q = q_yaw(z) * q_pitch(-elevation about y): tilts +x up for a rising wind
        ops[1].Set(self.Gf.Quatf(cy * ce, sy * se, -cy * se, sy * ce)); ops[2].Set(self.Gf.Vec3f(min(0.045 * s, 0.5), 1.0, 1.0))   # length grows with the wind speed

    def frame_path(self, pts: np.ndarray) -> None:
        """Fixed camera that sees the whole true path (plus a margin for the predictions)."""
        lo, hi = pts.min(0), pts.max(0); c = (lo + hi) / 2; r = float(max(hi[0] - lo[0], hi[1] - lo[1])) / 2 + 1.0
        self._fixed_tgt = c; d = r * 2.1
        self._fixed_eye = c + d * np.array([-0.55, -0.80, 0.85])

    def aim(self, target: np.ndarray, smooth: float = 0.15) -> None:
        Gf = self.Gf
        if self.camera == "iso":                          # chase camera with a fixed isometric direction: the drone stays large and the view angle never changes
            tgt = np.asarray(target, dtype=float); el, az = math.radians(self.cam_elev), math.radians(self.cam_az)
            off = self.cam_dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            self._tgt = tgt if self._tgt is None else self._tgt + 0.25 * (tgt - self._tgt)
            self._basis = view_basis(self._tgt + off, self._tgt)
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(self._tgt + off)), Gf.Vec3d(*self._tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
            xf = self.UsdGeom.Xformable(self.cam.GetPrim()); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(m); return
        if self.camera == "overview" and getattr(self, "_fixed_eye", None) is not None:
            self._basis = view_basis(self._fixed_eye, self._fixed_tgt)
            m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self._fixed_eye), Gf.Vec3d(*self._fixed_tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
            xf = self.UsdGeom.Xformable(self.cam.GetPrim()); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(m); return
        tgt = np.asarray(target, dtype=float); eye_goal = tgt + np.array([-1.7, -1.7, 1.1])
        self._tgt = tgt if self._tgt is None else self._tgt + smooth * (tgt - self._tgt)
        self._eye = eye_goal if self._eye is None else self._eye + smooth * (eye_goal - self._eye)
        self._basis = view_basis(self._eye, self._tgt)
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*self._eye), Gf.Vec3d(*self._tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
        xf = self.UsdGeom.Xformable(self.cam.GetPrim()); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(m)

    def basis(self):
        return getattr(self, "_basis", None)

    def grab(self) -> np.ndarray:
        self.rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
        img = self.ann.get_data()
        return np.asarray(img)[..., :3].astype(np.uint8)


# ------------------------------------------------------------------------------------------------ one episode
def render_episode(sim, scene: Scene, cfg: dict, dataset: Path, row: dict, ep, preds: dict, horizon: int, names: list[str], colours: list[str],
                   out_dir: Path, fps: float, keep_frames: bool, shards) -> dict[str, Any]:
    from physiworld_uav.data.writer import read_episode
    from physiworld_uav.drones.params import DroneParams
    from physiworld_uav.experiments.generate import _sim_settings
    from physiworld_uav.experiments.runner import Termination, run_episode
    from physiworld_uav.visualization.plot_trajectories import wind_of

    eid = row["episode_id"]; D = int(row["sim"]["control_decimation"]); dt_model = float(ep.dt); truth = ep.states
    index = json.loads((dataset / "index.json").read_text()); where = {r["episode_id"]: r["shard"] for r in index["episodes"]}
    stored, smeta = read_episode(dataset / where[eid], eid)
    wind_ts = shards.get(eid, "environment/wind_W")                       # physics-rate wind, for the arrow
    speed, az = wind_of(ep); n_ctrl = len(truth) - 1
    frames = out_dir / "frames" / eid; shutil.rmtree(frames, ignore_errors=True); frames.mkdir(parents=True)
    state = {"n": 0}; trail: list[np.ndarray] = []
    scene.set_curve(scene.truth_full, truth[:, :3]); scene.frame_path(truth[:, :3])
    seg_cache: dict[str, dict[int, np.ndarray]] = {n: {} for n in names}

    def hook(k: int, n_steps: int) -> None:
        j = k // D
        try:
            if j >= len(truth):
                return
            tpos = truth[j, :3]; trail.append(tpos.copy())
            rows = []
            for n, c in zip(names, colours):
                starts, pr = preds[n]; p = prediction_at(j, starts, pr, truth, horizon); err = position_error(j, starts, pr, truth, horizon)
                if p is None:
                    scene.set_pose(scene.ghost[n], (0, 0, -50), (1, 0, 0, 0), visible=False)
                else:
                    st, w = p; scene.set_pose(scene.ghost[n], st[:3], st[6:10]); s0 = int(starts[w])
                    seg_cache[n][w] = np.vstack([truth[s0, :3], pr[w, :, :3]])          # every predicted 1 s path stays visible
                cur = max(seg_cache[n]) if seg_cache[n] else None
                scene.set_segments(scene.path_past[n], [seg_cache[n][w] for w in sorted(seg_cache[n]) if w != cur])
                scene.set_segments(scene.path[n], [seg_cache[n][cur]] if cur is not None else [])
                rows.append((LABELS.get(n, n), c, err))
            scene.set_curve(scene.truth_path, np.array(trail))
            kw = min(k, wind_ts.shape[0] - 1); scene.set_wind(tpos + np.array([0.0, 0.0, 0.45]), wind_ts[kw]); scene.aim(tpos)
            img = scene.grab()
            img = annotate(img, title=f"{eid}", subtitle=f"{row['split_role']} · {row.get('scenario_template')}", wind=wind_direction(row),
                           t=j * dt_model, t_total=n_ctrl * dt_model, rows=rows,
                           basis=scene.basis(), footer="True path: thin dark line (full) and black (flown so far). Coloured paths and drones: open-loop predictions of 1 s, restarted from the true state every second.")
            from PIL import Image
            Image.fromarray(img).save(frames / f"{state['n']:05d}.png"); state["n"] += 1
        except Exception as exc:                                         # never break the simulation because of the rendering
            print(f"frame {j} failed: {exc}", flush=True)

    replay = None
    if row.get("replay_of"):
        base, _ = read_episode(dataset / where[row["replay_of"]], row["replay_of"]); replay = base["actions/rotor_cmd"][::D]
    arrays, _ = run_episode(sim, row, DroneParams.from_dict(cfg["drone"]), termination=Termination.from_dict(cfg["limits"]["termination"]),
                            config_hash=smeta.config_hash, dataset_version=smeta.dataset_version, replay_commands=replay,
                            sim_settings=_sim_settings(sim), progress=hook)
    diff = {}
    for key in ("ground_truth/position_W", "ground_truth/velocity_W"):
        if key in arrays and key in stored and arrays[key].shape == stored[key].shape:
            diff[key] = float(np.nanmax(np.abs(arrays[key].astype(np.float64) - stored[key].astype(np.float64))))
    video = out_dir / f"{eid}.mp4"
    encode_video(frames, video, fps)
    if not keep_frames:
        shutil.rmtree(frames, ignore_errors=True)
    print(f"wrote {video}  frames={state['n']}  replay-vs-stored max diff {diff}", flush=True)
    return {"episode": eid, "video": str(video), "frames": state["n"], "replay_max_abs_diff": diff}


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="model specs as for the evaluation: b1_kv, b2=<checkpoint>, b3=<checkpoint>, ...")
    ap.add_argument("--manifest", type=Path, default=None, help="a manifest subset (JSONL, e.g. an earlier selection.jsonl); default: select from the dataset manifest")
    ap.add_argument("--roles", nargs="+", default=list(OOD_ROLES))
    ap.add_argument("--per-template", type=int, default=1, help="episodes per scenario template and role (1 or 2)")
    ap.add_argument("--templates-per-role", type=int, default=None, help="instead of --per-template: this many episodes per OOD role, each of a DIFFERENT scenario template (moving ones first: circle, translation, helix, ..., hover last)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=20.0, help="video frame rate; the model step is 50 ms, so 20 is real time and 10 is half speed")
    ap.add_argument("--size", nargs=2, type=int, default=[1280, 720])
    ap.add_argument("--camera", choices=["iso", "overview", "follow"], default="iso", help="iso: chase camera with a fixed isometric direction (default); overview: fixed camera framing the whole path; follow: chase camera from a fixed world offset")
    ap.add_argument("--cam-elevation", type=float, default=50.0, help="iso camera elevation above the horizon [deg] (35.3 = classic isometric, 90 = straight from above)")
    ap.add_argument("--cam-azimuth", type=float, default=225.0, help="iso camera azimuth [deg]; 225 looks from the south-west towards the north-east")
    ap.add_argument("--cam-distance", type=float, default=3.0, help="iso camera distance from the vehicle [m]")
    ap.add_argument("--device", default="auto"); ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--select-only", action="store_true", help="write selection.jsonl and stop (no models, no Isaac Sim)")
    a, _kit = ap.parse_known_args(argv)                                     # --/renderer/... flags are for Kit (read from sys.argv by SimulationApp)
    ds = a.dataset; a.out.mkdir(parents=True, exist_ok=True)
    from physiworld_uav.experiments.plan import Manifest
    all_rows = list(Manifest.read_rows(a.manifest or ds / "manifest.jsonl"))
    roles = a.roles if not a.manifest else sorted({r["split_role"] for r in all_rows})
    n_pt = (1 if a.templates_per_role else a.per_template) if not a.manifest else len(all_rows)
    by_key = select_rows(all_rows, roles, n_pt)
    if a.templates_per_role and not a.manifest:
        by_key = {k: by_key[k] for k in order_templates(by_key, roles)}                     # ordered: per role, moving templates first
    quota = a.templates_per_role if (a.templates_per_role and not a.manifest) else None
    cut = {}
    for k, ks in by_key.items():
        if quota is None or sum(1 for kk in cut if kk[0] == k[0]) < quota + 1:         # one spare template per role in case an episode is not model-ready
            cut[k] = ks
    by_key = cut
    chosen = [r for ks in by_key.values() for r in ks[:n_pt if not a.manifest else None]]
    (a.out / "selection.jsonl").write_text("\n".join(json.dumps(r) for r in chosen) + "\n")
    print(f"{len(chosen)} candidate episodes over {len(by_key)} (role, template) groups -> {a.out/'selection.jsonl'}")
    if a.select_only:
        return
    done, horizon = predict_all(ds, a.models, by_key, n_pt, a.device, role_quota=quota)
    names = [model_name(s) for s in a.models]; colours = [colour_of(n, i) for i, n in enumerate(names)]
    # Isaac Sim starts only now: SimulationApp.close() kills the interpreter, so everything is finished before it is closed
    from omegaconf import OmegaConf
    from physiworld_uav.experiments.generate import _make_sim
    from physiworld_uav.visualization.figure_data import Shards
    cfg = OmegaConf.to_container(OmegaConf.load(ds / "resolved_config.yaml"), resolve=True)
    sim = _make_sim(cfg["physics"], done[0][0])
    scene = Scene(names, colours, (a.size[0], a.size[1]), a.camera, a.cam_elevation, a.cam_azimuth, a.cam_distance)
    shards = Shards(ds); log = []
    for row, ep, preds in done:
        log.append(render_episode(sim, scene, cfg, ds, row, ep, preds, horizon, names, colours, a.out, a.fps, a.keep_frames, shards))
        (a.out / "render_log.json").write_text(json.dumps(log, indent=2))
    sim.close()


if __name__ == "__main__":
    main()
