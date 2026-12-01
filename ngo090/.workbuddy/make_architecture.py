# Architecture diagram for the report (Figure 1).
# PaySim data -> preprocessing -> three detectors -> risk engine -> verdict
# -> policy decision -> review/case/audit workflow.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("docs/assets")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1a2233"
NAVY = "#1f3a5f"
BLUE = "#2d5b8e"
TEAL = "#0e7c6b"
AMBER = "#b07818"
GREY = "#5b6472"

fig, ax = plt.subplots(figsize=(12.4, 6.0), dpi=200)
ax.set_xlim(0, 124)
ax.set_ylim(0, 60)
ax.axis("off")
fig.patch.set_facecolor("white")


def box(x, y, w, h, title, lines, fc, fs=8.6, tfs=9.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                linewidth=1.2, edgecolor=fc, facecolor=fc))
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center",
            fontsize=tfs, fontweight="bold", color="white")
    ax.text(x + w / 2, y + (h - 5.0) / 2, "\n".join(lines), ha="center", va="center",
            fontsize=fs, color="white", linespacing=1.45)


def arrow(x1, y1, x2, y2, color=GREY, lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=lw, color=color,
                                 shrinkA=2, shrinkB=2))


def note(x, y, text):
    ax.text(x, y, text, ha="center", fontsize=8.4, color=GREY, style="italic")


# ---- main pipeline (top row) ------------------------------------------------
Y, H = 40, 16
box(1, Y, 17, H, "PaySim data",
    ["6.36M transactions,", "743 hourly steps", "labels by construction"], NAVY)
box(21, Y, 19, H, "Preprocessing",
    ["temporal split 1-500 /", "501-743", "leakage audit: 5 features"], BLUE)
box(43, Y, 20, H, "Three detectors",
    ["logistic regression", "XGBoost", "isolation forest"], BLUE)
box(66, Y, 18, H, "Risk engine",
    ["learned stacker blends", "the scores into one", "0-100 risk percentile"], TEAL)
box(87, Y, 17, H, "Verdict",
    ["fraud / suspicious /", "not fraud - read from", "measured band rates"], TEAL)

for x1, x2 in ((18, 21), (40, 43), (63, 66), (84, 87)):
    arrow(x1, Y + H / 2, x2, Y + H / 2)

note(41.5, Y + H + 2.6, "detection  -  what the model believes")

# ---- policy decision (middle) ----------------------------------------------
YP, HP = 22, 13
box(52, YP, 34, HP, "Policy decision",
    ["block / review thresholds,", "daily review capacity (150/day), cost model",
     "approve | review | block"], AMBER, fs=8.0)
arrow(95.5, Y, 87, YP + HP)          # verdict -> policy decision (single arrow)
note(33, YP + HP + 1.8, "decision  -  what the policy does")

# ---- operational workflow (bottom row) -------------------------------------
YW, HW = 1.5, 13
box(28, YW, 20, HW, "Auto-block", ["transaction stopped,", "friction cost priced in"], "#7d2a2a", fs=8.2)
box(52, YW, 22, HW, "Review queue", ["analyst checks the case;", "overflow = capacity starved"], AMBER, fs=8.2)
box(78, YW, 22, HW, "Approve", ["released to the rail,", "outcome recorded"], TEAL, fs=8.2)

arrow(69, YP, 38, YW + HW)
arrow(69, YP, 63, YW + HW)
arrow(69, YP, 89, YW + HW)

# ---- persistence strip ------------------------------------------------------
box(104, YW, 18, HW, "Cases & audit",
    ["SQLite: cases,", "approvals,", "decision audit log"], GREY, fs=8.0)
arrow(102.6, YW + HW / 2, 104, YW + HW / 2, lw=1.3)

note(64, YW + HW + 2.0, "outcome  -  what actually happened")

fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white")
print("saved", OUT / "architecture.png")
