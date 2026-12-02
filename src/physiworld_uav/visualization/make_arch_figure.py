"""Architecture figure of the proposed world model (Chapter 3, Section 3.3), without layer sizes.

    python -m physiworld_uav.visualization.make_arch_figure [--out outputs/figures/arch_generic]

Same style rules as make_framework_figure.py: strict grid, equal boxes inside a panel, horizontal/vertical
arrows only, arrow colour = colour of the source box.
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

C = dict(learn="#0072B2", resid="#7B4EA3", prior="#009E73", nopar="#E69F00", data="#6B7785",
         dark="#34495E", panel="#F3F6FA", txt="#222222")
FS_PANEL, FS_BOX, FS_CAP, FS_LAB, FS_TAG = 12.5, 10, 8.5, 9, 10
PAD, G, TC_GAP = 0.4, 3.2, 0.35
XM = 4.0                            # x of the dashed feedback line, just inside the panel edge
TITLE_X = XM + 1.8                  # titles start to the right of the feedback line

fig, ax = plt.subplots(figsize=(11.75, 7.8))
ax.set_xlim(0, 104); ax.set_ylim(-3.2, 63.5); ax.axis("off")

def panel(x, y, w, h, title, sec, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=C["panel"], ec=edge, lw=1.6))
    ax.text(TITLE_X, y + h - 1.6, title, color=edge, fontsize=FS_PANEL, fontweight="bold", va="top")   # right of the feedback line
    ax.text(x + w - 1.2, y + h - 1.7, sec, color=edge, fontsize=FS_TAG, va="top", ha="right", style="italic")

def box(x, y, w, h, title, color, cap):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=color, ec="none"))
    th = 1.3 * (title.count("\n") + 1); ch = 0.92 * (cap.count("\n") + 1); grp = th + TC_GAP + ch
    ax.text(x + w/2, y + h/2 + grp/2 - th/2, title, color="white", fontsize=FS_BOX, fontweight="bold", ha="center", va="center", linespacing=1.2)
    ax.text(x + w/2, y + h/2 - grp/2 + ch/2, cap, color="white", fontsize=FS_CAP, ha="center", va="center", linespacing=1.2)

def line(xs, ys, color=C["txt"], lw=1.8, ls="-", zorder=2):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)

def arrow(p, q, color=C["txt"], lw=1.8, ms=13, ls="-"):
    assert p[0] == q[0] or p[1] == q[1], (p, q)              # horizontal or vertical only
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

def label(x, y, s, ha="center", color=C["txt"], style="normal"):
    ax.text(x, y, s, color=color, fontsize=FS_LAB, ha=ha, va="center", style=style,
            bbox=dict(fc=C["panel"], ec="none", pad=1.0), zorder=5)

# ---- grid: 5 columns, 2 rows per panel ----
W, Hh, GX = 19.0, 8.0, 4.5
X1 = XM + 5.0                       # first box column; xs[0] is only a placeholder (that column is no longer used)
xs = [X1 + (i - 1) * (W + GX) for i in range(5)]; cx = [x + W / 2 for x in xs]
PX = 0.8; PW = (xs[4] + W + 4.5) - PX
# bottom panel (physical transition)
Y2 = 1.5; rB2 = Y2 + 4.2; rA2 = rB2 + Hh + G; top2 = rA2 + Hh + 7.4
# top panel (latent path)
Y1 = top2 + 3.6; rB1 = Y1 + 4.2; rA1 = rB1 + Hh + G; top1 = rA1 + Hh + 5.2
panel(PX, Y2, PW, top2 - Y2, "Physical transition (physics prior + learned residual)", "Sec. 3.3, 3.4", C["prior"])
panel(PX, Y1, PW, top1 - Y1, "Latent path (memory)", "Sec. 3.3", C["learn"])
ax.set_ylim(-3.2, top1 + 1.2); fig.set_size_inches(11.75, 0.117 * (top1 + 4.4))      # height follows the layout
yc = lambda r: r + Hh / 2

# ---- latent path ----
box(xs[1], rA1, W, Hh, "IMU\ninput", C["data"], "real $o_j$; $\\varphi$ in prediction")
box(xs[1], rB1, W, Hh, "History\nencoder $E$", C["learn"], "$e_j=E(o_j)$")
box(xs[2], rB1, W, Hh, "Latent\ntransition $\\mathcal{G}$", C["learn"], "$h_j=\\mathcal{G}(h_{j-1},e_j,u_{j-1})$")
box(xs[3], rB1, W, Hh, "Decoder\n$D$", C["learn"], "$\\hat s_j=D(h_j)$")
box(xs[4], rB1, W, Hh, "State\nestimate", C["data"], "training only")
box(xs[2], rA1, W, Hh, "Previous\naction", C["data"], "$u_{j-1}$")
arrow((cx[1], rA1 - PAD), (cx[1], rB1 + Hh + PAD), color=C["data"])                  # IMU input -> encoder (downwards)
arrow((xs[1] + W + PAD, yc(rB1)), (xs[2] - PAD, yc(rB1)), color=C["learn"])
arrow((cx[2], rA1 - PAD), (cx[2], rB1 + Hh + PAD), color=C["data"])
arrow((xs[2] + W + PAD, yc(rB1)), (xs[3] - PAD, yc(rB1)), color=C["learn"])
arrow((xs[3] + W + PAD, yc(rB1)), (xs[4] - PAD, yc(rB1)), color=C["learn"])
label((xs[2] + W + xs[3]) / 2, yc(rB1) + 1.7, "$h_j$")

# ---- physical transition ----
box(xs[1], rA2, W, Hh, "State and\naction", C["data"], "first step: given $s_t$\nlater: $\\tilde s_t$; action $u_t$")
box(xs[2], rA2, W, Hh, "Learned\nresidual $d_\\theta$", C["resid"], "acts on $\\dot v$ and $\\dot\\omega$")
box(xs[2], rB2, W, Hh, "Physics\nprior $f_{\\mathrm{phys}}$", C["prior"], "rigid body, no aerodynamics")
box(xs[3], rA2, W, Hh, "Sum and\nintegration $\\Psi$", C["dark"], "$\\dot x=f_{\\mathrm{phys}}+d_\\theta$")
box(xs[4], rA2, W, Hh, "Next state", C["data"], "$\\tilde s_{t+1}$")
box(xs[4], rB2, W, Hh, "Synthetic\nIMU $\\varphi$", C["nopar"], "no learned parameters")
arrow((cx[2], rB1 - PAD), (cx[2], rA2 + Hh + PAD), color=C["learn"], lw=2.0)         # latent -> residual
label(cx[2] + 1.0, top2 + (Y1 - top2) / 2, "$h_t$", ha="left")      # middle of the gap between the panels
arrow((xs[1] + W + PAD, yc(rA2)), (xs[2] - PAD, yc(rA2)), color=C["data"])           # state/action -> residual
line([cx[1], cx[1]], [rA2 - PAD, yc(rB2)], color=C["data"]); arrow((cx[1], yc(rB2)), (xs[2] - PAD, yc(rB2)), color=C["data"])   # -> prior
line([xs[2] + W + PAD, cx[3]], [yc(rB2), yc(rB2)], color=C["prior"]); arrow((cx[3], yc(rB2)), (cx[3], rA2 - PAD), color=C["prior"])  # prior -> sum
arrow((xs[2] + W + PAD, yc(rA2)), (xs[3] - PAD, yc(rA2)), color=C["resid"])         # residual -> sum
arrow((xs[3] + W + PAD, yc(rA2)), (xs[4] - PAD, yc(rA2)), color=C["dark"])          # sum -> next state
arrow((cx[4], rA2 - PAD), (cx[4], rB2 + Hh + PAD), color=C["data"])                  # next state -> synthetic IMU
# next state is the state of the following step (free-running rollout); first step uses the given true state
yf = rA2 + Hh + 3.3
line([cx[4], cx[4], cx[1]], [rA2 + Hh + PAD, yf, yf], color=C["data"], zorder=1)
arrow((cx[1], yf), (cx[1], rA2 + Hh + PAD), color=C["data"])
label((cx[3] + cx[4]) / 2, yf, "$\\tilde s_{t+1}$ is the state of the next step")
# synthetic IMU fed back in place of the real IMU (prediction mode): left margin, orthogonal path
xm, yb = XM, rB2 - 2.1
DOT = (0, (1, 2.2))                                  # dotted: the feedback exists only in prediction mode
xh = xs[1] - PAD - 1.8                                # the last 1.8 units are the solid arrowhead
line([cx[4], cx[4], xm, xm, xh], [rB2 - PAD, yb, yb, yc(rA1), yc(rA1)], color=C["nopar"], lw=2.2, ls=DOT)
arrow((xh, yc(rA1)), (xs[1] - PAD, yc(rA1)), color=C["nopar"])
label(xm + 1.0, yc(rB2), "prediction mode:\n$\\varphi$ replaces\nthe real IMU", ha="left", color=C["nopar"], style="italic")

# ---- legend ----
lg = [(C["learn"], "learned E, G, D"), (C["resid"], "learned residual"), (C["prior"], "physics prior"),
      (C["nopar"], "no parameters"), (C["dark"], "sum + integration"), (C["data"], "data / state")]
x0 = 3.0
for col, t in lg:
    ax.add_patch(FancyBboxPatch((x0, -1.8), 1.6, 1.2, boxstyle="round,pad=0,rounding_size=0.2", fc=col, ec="none"))
    ax.text(x0 + 2.1, -1.2, t, fontsize=FS_LAB, va="center")
    x0 += 16.5

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "outputs" / "figures" / "arch_generic"))
out = Path(ap.parse_args().out); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix(".png"), dpi=180); fig.savefig(out.with_suffix(".pdf"))
