import re, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "PARSeq", "runs")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overleaf", "figures")
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
C1, C2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

def curve(run):
    ep, cer = [], []
    for l in open(os.path.join(RUNS, run, "train.log"), encoding="utf-8"):
        m = re.match(r"epoch\s+(\d+)/\d+: .*val CER ([\d.]+)", l)
        if m: ep.append(int(m[1])); cer.append(float(m[2]))
    return ep, cer

# Fig: training curves (gold val, greedy), no synthetic data
def curve_d(run):
    d = {}
    for l in open(os.path.join(RUNS, run, "train.log"), encoding="utf-8"):
        m = re.match(r"epoch\s+(\d+)/\d+: .*val CER ([\d.]+)", l)
        if m: d[int(m[1])] = float(m[2])
    e = sorted(d); return e, [d[i] for i in e]
fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
for run, lab, c, ls in [("gold256", "64×256 input, 40 epochs", "#9aa0a6", ":"), ("gold512", "64×512 input, 40 epochs", C2, "--"), ("gold512_e80", "64×512 input, 80 epochs (final)", C1, "-")]:
    e, v = curve_d(run); ax.plot(e, v, color=c, lw=1.4, ls=ls, label=lab)
    ax.annotate(f"{min(v):.3f}", (e[v.index(min(v))], min(v)), textcoords="offset points", xytext=(0, -11), fontsize=7.5, color=INK, ha="center")
ax.set_xlabel("Epoch"); ax.set_ylabel("Gold val CER (greedy)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_ylim(0, 0.7); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_curves.png")); plt.close(fig)

# Fig: progress bars on gold val
stages = ["Zero-shot word model (64×256)", "Line FT 64×256, 40 ep", "Line FT 64×512, 40 ep", "Line FT 64×512, 80 ep", "+ beam search (width 10)"]
vals = [0.525, 0.341, 0.241, 0.203, 0.168]
fig, ax = plt.subplots(figsize=(3.4, 2.0), dpi=300)
cols = [C1 if i == len(vals)-1 else "#86b6ef" for i in range(len(vals))]
y = list(range(len(vals)))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
for yi, v in zip(y, vals): ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels(stages, fontsize=7.5); ax.set_xlabel("Gold val CER (lower is better)")
ax.set_xlim(0, 0.62); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_progress.png")); plt.close(fig)

# Fig: architecture (one column, two rows)
fig, ax = plt.subplots(figsize=(3.45, 2.5), dpi=300); ax.set_xlim(-1, 100); ax.set_ylim(0, 72); ax.axis("off")
W, H, G = 28, 20, 6
xs = [1, 1+W+G, 1+2*(W+G)]
top = [("Input line\n64×512 RGB\naspect-ratio pad", "#f3f2ee"), ("Patch embed\n4×8 patches →\n1,024 × 192", "#cde2fb"), ("ViT encoder\n12 blocks\n5.55M params", "#9ec5f4")]
bot = [("Beam search\nwidth 10\n→ Khmer text", "#f3f2ee"), ("Linear head\n192 → 188\ntokens", "#fbd6c4"), ("AR decoder\n1 layer, causal\n+ cross-attn", "#fbd6c4")]
def box(x, y, t, c):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.3,rounding_size=1.5", fc=c, ec=MUTED, lw=0.6))
    ax.text(x+W/2, y+H/2, t, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.35)
yt, yb = 44, 10
arr = dict(arrowstyle="-|>", color=INK, lw=0.7)
for i, (t, c) in enumerate(top):
    box(xs[i], yt, t, c)
    if i < 2: ax.annotate("", (xs[i+1]-0.6, yt+H/2), (xs[i]+W+0.6, yt+H/2), arrowprops=arr)
for i, (t, c) in enumerate(bot):
    box(xs[i], yb, t, c)
    if i < 2: ax.annotate("", (xs[i]+W+0.6, yb+H/2), (xs[i+1]-0.6, yb+H/2), arrowprops=arr)
ax.annotate("", (xs[2]+W/2, yb+H+0.8), (xs[2]+W/2, yt-0.8), arrowprops=dict(arrowstyle="-|>", color=C1, lw=0.9))
ax.text(xs[2]+W/2-1.5, (yt+yb+H)/2, "image features\n(keys/values)", ha="right", va="center", fontsize=6.2, color=C1)
ax.text(50, 68.5, "Image encoder: PARSeq-tiny, pretrained, fine-tuned", ha="center", fontsize=6.6, color=MUTED, style="italic")
ax.text(50, 3.2, "Text decoder: trained from scratch (0.68M params)", ha="center", fontsize=6.6, color=MUTED, style="italic")
fig.savefig(os.path.join(OUT, "fig_arch.png"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("ok")
