"""Fig. 2 of the report: the four-stage framework (model design, data generation, training, evaluation).

Standalone matplotlib script, no simulator needed:
    python -m physiworld_uav.visualization.make_framework_figure [--out outputs/figures/framework]
Writes <out>.png and <out>.pdf. Layout is a strict grid (equal boxes inside each stage, equal gaps,
horizontal/vertical arrows only, arrow colour = colour of the source box).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Liberation Serif", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

C = dict(learn="#0072B2", resid="#7B4EA3", prior="#009E73", sim="#E69F00", data="#6B7785",
         ev="#1F8A8A", env="#D55E00", panel="#F3F6FA", txt="#222222", dark="#34495E", idg="#4C9F70")
FS_STAGE, FS_BOX, FS_CAP, FS_LAB, FS_TAG = 12.5, 10, 8.5, 9, 10     # one size per role
TC_GAP = 0.35                                                      # gap between a box title and its caption
PAD = 0.4                                                           # gap between an arrow tip and a box

fig, ax = plt.subplots(figsize=(14, 7.4))
ax.set_xlim(0, 100); ax.set_ylim(-3.2, 54.7); ax.axis("off")

def panel(x, y, w, h, title, sec, edge, sec_x=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=C["panel"], ec=edge, lw=1.6))
    ax.text(x + 1.2, y + h - 1.6, title, color=edge, fontsize=FS_STAGE, fontweight="bold", va="top")
    if sec_x is None:
        ax.text(x + w - 1.2, y + h - 1.7, sec, color=edge, fontsize=FS_TAG, va="top", ha="right", style="italic")
    else:
        ax.text(sec_x, y + h - 1.7, sec, color=edge, fontsize=FS_TAG, va="top", style="italic")

def box(x, y, w, h, title, color, cap=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=color, ec="none"))
    if cap:
        th = 1.3 * (title.count("\n") + 1); ch = 0.92 * (cap.count("\n") + 1)   # text heights in axis units
        grp = th + TC_GAP + ch
        ax.text(x + w/2, y + h/2 + grp/2 - th/2, title, color="white", fontsize=FS_BOX, fontweight="bold", ha="center", va="center", linespacing=1.2)
        ax.text(x + w/2, y + h/2 - grp/2 + ch/2, cap, color="white", fontsize=FS_CAP, ha="center", va="center", linespacing=1.2)
    else:
        ax.text(x + w/2, y + h/2, title, color="white", fontsize=FS_BOX, fontweight="bold", ha="center", va="center", linespacing=1.2)

def arrow(p, q, color=C["txt"], lw=1.8, ms=13):
    assert p[0] == q[0] or p[1] == q[1], (p, q)            # horizontal or vertical only
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0))

def line(xs, ys, color=C["txt"], lw=1.8, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt")

def label(x, y, s, color=C["txt"], ha="center", style="normal", bold=False):
    ax.text(x, y, s, color=color, fontsize=FS_LAB, ha=ha, va="center", style=style, linespacing=1.2,
            fontweight="bold" if bold else "normal")

# ---------------- grid constants ----------------
Y2, B2H, B2Y = 1.5, 9.6, 5.7                 # row 2 (stage 2)
T_ZONE, B_MARG = 5.2, 4.2                    # title zone / bottom margin used by every row-1 panel
H2 = (B2Y + B2H + T_ZONE) - Y2
Y1, P1 = Y2 + H2 + 3.6, 29.6                 # row 1
c_bot, c_top = Y1 + B_MARG, Y1 + P1 - T_ZONE # common content band of row 1
G = 3.2                                       # gap between boxes inside every panel

# ---------------- Row 1 panels ----------------
panel(0.8, Y1, 41, P1, "Stage 1  Model design", "Sec. 3.3, 3.4", C["learn"])
panel(46.5, Y1, 22, P1, "Stage 3  Training", "Sec. 3.5", C["learn"])
panel(73.2, Y1, 26, P1, "Stage 4  Evaluation", "Sec. 3.8, Ch. 4", C["ev"])

# ---- Stage 1: 2 rows x 3 columns, equal boxes ----
w1, h1 = 10.2, (c_top - c_bot - G) / 2
xs1 = [2.8, 2.8 + w1 + G, 2.8 + 2 * (w1 + G)]
yA, yB = c_bot + h1 + G, c_bot
cx = [x + w1 / 2 for x in xs1]
box(xs1[0], yA, w1, h1, "Observation\nhistory", C["data"], "$o_{t-K+1:t}$")
box(xs1[1], yA, w1, h1, "History\nencoder", C["learn"], "latent $h_t$")
box(xs1[2], yA, w1, h1, "Predicted\nstates", C["data"], "$\\hat s_{t+1:t+H}$")
box(xs1[0], yB, w1, h1, "Simplified\nphysics prior", C["prior"], "$f_{\\mathrm{phys}}$; inputs $s,u$")
box(xs1[1], yB, w1, h1, "Learned\nresidual", C["resid"], "$d_\\theta$; inputs $h,s,u$")
box(xs1[2], yB, w1, h1, "Numerical\nintegration", C["dark"], "next state")
ymA, ymB = yA + h1 / 2, yB + h1 / 2
arrow((xs1[0] + w1 + PAD, ymA), (xs1[1] - PAD, ymA), color=C["data"])                         # history -> encoder
arrow((cx[1], yA - PAD), (cx[1], yB + h1 + PAD), color=C["learn"])           # latent -> residual
label(cx[1] + 1.0, yB + h1 + G / 2, "$h_t$", ha="left")
ax.text((xs1[0] + w1 + xs1[1]) / 2, ymB, "+", fontsize=16, ha="center", va="center", fontweight="bold")
arrow((xs1[1] + w1 + PAD, ymB), (xs1[2] - PAD, ymB), color=C["resid"])                         # residual -> integration
arrow((cx[2], yB + h1 + PAD), (cx[2], yA - PAD), color=C["dark"])                             # integration -> predicted
yr = c_bot - 2.0                                                            # prior -> integration (right angles)
line([cx[0], cx[0], cx[2]], [yB - PAD, yr, yr], color=C["prior"]); arrow((cx[2], yr), (cx[2], yB - PAD), color=C["prior"])

# ---- Stage 3 and 4: 3 rows, equal boxes ----
h3 = (c_top - c_bot - 2 * G) / 3
r = [c_bot + 2 * (h3 + G), c_bot + (h3 + G), c_bot]            # row 1 (top), 2, 3 (bottom)
x3, w3 = 48.5, 18.0; cx3 = x3 + w3 / 2
box(x3, r[0], w3, h3, "Autoregressive\nmulti-step rollout", C["learn"])
box(x3, r[1], w3, h3, "Multi-step\nprediction loss", C["learn"])
box(x3, r[2], w3, h3, "Trained world\nmodel $F_\\theta$", C["dark"])
arrow((cx3, r[0] - PAD), (cx3, r[1] + h3 + PAD), color=C["learn"]); arrow((cx3, r[1] - PAD), (cx3, r[2] + h3 + PAD), color=C["learn"])

x4, w4 = 75.2, 22.0; cx4 = x4 + w4 / 2
wsm = (w4 - G) / 2
box(x4, r[0], w4, h3, "Model performance and\nreliable horizon", C["ev"])
box(x4, r[1], w4, h3, "Open-loop autoregressive\nrollout (known actions)", C["ev"])
box(x4, r[2], wsm, h3, "Held-out ID\nepisodes", C["dark"])
box(x4 + wsm + G, r[2], wsm, h3, "OOD\nepisodes", C["dark"])
cid, cood = x4 + wsm / 2, x4 + wsm + G + wsm / 2
arrow((cx4, r[1] + h3 + PAD), (cx4, r[0] - PAD), color=C["ev"])              # rollout -> compare (upwards)
ymid = r[2] + h3 + G / 2                                                      # episodes merge into the rollout
line([cid, cid], [r[2] + h3, ymid], color=C["dark"]); line([cood, cood], [r[2] + h3, ymid], color=C["dark"])
line([cid, cood], [ymid, ymid], color=C["dark"])
arrow((cx4, ymid), (cx4, r[1] - PAD), color=C["dark"])

# ---- between the row-1 panels (horizontal) ----
yf = r[0] + h3 / 2
arrow((41.8, yf), (x3 - PAD, yf), color=C["learn"]); label(44.15, yf + 1.7, "model", style="italic")
yft, yro, xv = r[2] + h3 / 2, r[1] + h3 / 2, 70.85                          # trained model -> rollout
line([x3 + w3 + PAD, xv, xv], [yft, yft, yro], color=C["dark"]); arrow((xv, yro), (x4 - PAD, yro), color=C["dark"])
label(xv - 0.5, (yft + yro) / 2, "$F_\\theta$", ha="right")

# ---------------- Row 2: three equal boxes ----------------
panel(0.8, Y2, 98.4, H2, "Stage 2  Data generation", "Sec. 3.2, 3.6, 3.7", C["sim"], sec_x=21.5)
g2 = 4.5; w2 = (94.4 - 2 * g2) / 3
xs2 = [2.8 + i * (w2 + g2) for i in range(3)]
box(xs2[0], B2Y, w2, B2H, "Domain randomisation\n+ wind disturbances $w_t$", C["env"], "vehicle parameters, mean wind, gusts, turbulence")
box(xs2[1], B2Y, w2, B2H, "Simulator rigid-body dynamics\n+ aerodynamic wrench", C["sim"], "full model, generates the truth")
box(xs2[2], B2Y, w2, B2H, "Simulated episodes", C["dark"], "observations $o_t$, actions $u_t$, ground-truth states $s_t$")
ym2 = B2Y + B2H / 2
arrow((xs2[0] + w2 + PAD, ym2), (xs2[1] - PAD, ym2), lw=2.0, color=C["env"])
arrow((xs2[1] + w2 + PAD, ym2), (xs2[2] - PAD, ym2), lw=2.0, color=C["sim"])
label((xs2[0] + w2 + xs2[1]) / 2, ym2 + 1.7, "$w_t$", color=C["env"], bold=True)

cxe = xs2[0] + w2 / 2; ytop2 = B2Y + B2H

# data -> training (right angles) / evaluation (vertical)
ye = 17.9
xt = xs2[2] + 3.8
line([xt, xt], [ytop2 + PAD, ye], color=C["dark"], lw=2.2)
line([xt, cx3], [ye, ye], color=C["dark"], lw=2.2)
arrow((cx3, ye), (cx3, Y1), color=C["dark"], lw=2.2)
label(cx3 + 0.9, ye + 1.4, "ID training episodes only", color=C["txt"], ha="left")
arrow((cid, ytop2 + PAD), (cid, r[2] - PAD), color=C["dark"], lw=2.2)
arrow((cood, ytop2 + PAD), (cood, r[2] - PAD), color=C["dark"], lw=2.2)

# ---------------- legend ----------------
lg = [(C["sim"], "simulator (full)"), (C["prior"], "physics prior"), (C["resid"], "learned residual"),
      (C["learn"], "learned / training"), (C["ev"], "evaluation"), (C["env"], "wind / OOD"),
      (C["data"], "data / state"), (C["dark"], "model / episodes")]
x0 = 2.0
for col, t in lg:
    ax.add_patch(FancyBboxPatch((x0, -1.8), 1.6, 1.2, boxstyle="round,pad=0,rounding_size=0.2", fc=col, ec="none"))
    ax.text(x0 + 2.1, -1.2, t, fontsize=FS_LAB, va="center")
    x0 += 12.2

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "outputs" / "figures" / "framework"))
out = Path(ap.parse_args().out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix(".png"), dpi=180)
fig.savefig(out.with_suffix(".pdf"))
