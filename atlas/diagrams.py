"""
Draws one diagram per concept where a picture explains the behavior.
Each diagram is registered against the exact entry name in the content
files; build.py refuses to build if a name does not match an entry.
Shapes follow the concept: curves for training dynamics, graphs for
architectures, matrices for attention, Venn for overlapping conditions.
Anything not taken from a source is labeled illustrative in its caption.
"""

import json
import os
import re
from math import erf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)

C = dict(blue="#2563EB", teal="#0D9488", amber="#D97706", coral="#E11D48", purple="#7C3AED",
         green="#16A34A", ink="#14213D", muted="#64748B", soft="#EEF2F7", grey="#94A3B8")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": C["muted"],
    "axes.labelcolor": C["ink"], "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
})

REG = []


def fig(name, caption, h=2.4, cols=1):
    def deco(fn):
        REG.append((name, caption, h, cols, fn))
        return fn
    return deco


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def canvas(ax, xlim=(0, 10), ylim=(0, 4)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def box(ax, x, y, w, h, text, color, fs=8, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec="white", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold")


def arr(ax, x1, y1, x2, y2, color=None, lw=1.4, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=color or C["muted"], lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def node(ax, x, y, r, color, text="", fs=8):
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=1.2))
    if text:
        ax.text(x, y, text, ha="center", va="center", color="white", fontsize=fs, fontweight="bold")


# ---------------------------------------------------------------- Part 1 math

@fig("Cosine similarity", "Only direction matters, not length. Related words point the same way (cosine near 1); unrelated words point elsewhere.")
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-0.3, 4.2), (-0.3, 2.5))
    a = np.array([3.0, 1.0])
    for k, (x, y, c) in {"doctor": (3.0, 1.0, C["blue"]), "physician": (1.9, 1.25, C["teal"]),
                         "banana": (0.35, 2.1, C["coral"])}.items():
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2))
        v = np.array([x, y])
        cs = a @ v / np.linalg.norm(a) / np.linalg.norm(v)
        ax.text(x + 0.07, y + 0.05, k if k == "doctor" else f"{k}\ncos = {cs:.2f}", color=c, fontsize=8.5, fontweight="bold")


@fig("Gradient descent", "Same valley, same start. A sensible learning rate walks steadily to the bottom (star); one too large bounces across the narrow direction of the valley.", h=2.4, cols=2)
def _(axs):
    X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
    Z = X ** 2 + 6 * Y ** 2
    for ax, lr, col in [(axs[0], 0.05, C["green"]), (axs[1], 0.16, C["coral"])]:
        ax.contour(X, Y, Z, levels=12, colors=C["muted"], linewidths=0.5, alpha=0.6)
        p = np.array([-2.6, 1.5])
        path = [p.copy()]
        for _ in range(25):
            p = p - lr * np.array([2 * p[0], 12 * p[1]])
            path.append(p.copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], "-o", color=col, ms=2.5, lw=1.3)
        ax.plot(0, 0, "*", color=C["ink"], ms=10)
        ax.set_title(f"learning rate {lr}", color=col, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])


@fig("Softmax", "Raw scores become probabilities that sum to 1, and the gaps get exaggerated: the top score takes most of the probability.", h=2.3, cols=2)
def _(axs):
    words = ["Paris", "Lyon", "London", "banana"]
    z = np.array([4.0, 2.0, 1.0, -1.0])
    p = np.exp(z) / np.exp(z).sum()
    axs[0].bar(words, z, color=C["blue"])
    axs[0].axhline(0, color=C["muted"], lw=0.6)
    axs[0].set_title("logits (raw scores)")
    axs[1].bar(words, p, color=C["teal"])
    axs[1].set_ylim(0, 1)
    axs[1].set_title("after softmax (probabilities)")
    for i, v in enumerate(p):
        axs[1].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)


@fig("Activation functions: sigmoid, tanh, ReLU, GELU, SwiGLU", "Each one bends a straight line differently. Sigmoid squashes into 0 to 1, tanh into −1 to 1, ReLU zeroes negatives, GELU is a smooth ReLU.", h=2.3)
def _(ax):
    x = np.linspace(-4, 4, 400)
    gelu = 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    for y, lab, c in [(1 / (1 + np.exp(-x)), "sigmoid", C["blue"]), (np.tanh(x), "tanh", C["purple"]),
                      (np.maximum(0, x), "ReLU", C["coral"]), (gelu, "GELU", C["green"])]:
        ax.plot(x, y, label=lab, color=c, lw=2)
    ax.axhline(0, color=C["muted"], lw=0.5)
    ax.axvline(0, color=C["muted"], lw=0.5)
    ax.set_ylim(-1.3, 3.2)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")


@fig("Cross-entropy loss", "Loss is −log of the probability given to the correct answer. Confident and right costs almost nothing; confident and wrong costs a lot.", h=2.3)
def _(ax):
    p = np.linspace(0.005, 1, 400)
    ax.plot(p, -np.log(p), color=C["coral"], lw=2)
    for pv in (0.9, 0.5, 0.1):
        ax.plot(pv, -np.log(pv), "o", color=C["ink"])
        ax.annotate(f"p = {pv}  →  loss {-np.log(pv):.2f}", (pv, -np.log(pv)), xytext=(8, 6),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("probability the model gave the correct token")
    ax.set_ylabel("loss")
    ax.set_ylim(0, 5.5)


@fig("Overfitting and generalization", "Training loss keeps falling. Validation loss turns upward once the model starts memorizing; the lowest validation point is where to stop. Illustrative curves.", h=2.3)
def _(ax):
    t = np.linspace(0, 10, 300)
    train = 1.8 * np.exp(-0.45 * t) + 0.08
    val = 1.8 * np.exp(-0.45 * t) + 0.25 + 0.02 * np.maximum(0, t - 3.5) ** 2
    ax.plot(t, train, color=C["blue"], lw=2, label="training loss")
    ax.plot(t, val, color=C["coral"], lw=2, label="validation loss")
    i = int(np.argmin(val))
    ax.axvline(t[i], color=C["green"], ls="--", lw=1.2)
    ax.text(t[i] + 0.15, 1.6, "best point to stop", color=C["green"], fontsize=8)
    ax.axvspan(t[i], 10, color=C["coral"], alpha=0.07)
    ax.text(8.2, 1.25, "overfitting", color=C["coral"], fontsize=8, ha="center")
    ax.set_xlabel("training time")
    ax.set_ylabel("loss")
    ax.legend(frameon=False, fontsize=8)


@fig("Learning rate and schedules", "A short linear warmup avoids early instability, then cosine decay lets training settle gently into a minimum.", h=2.2)
def _(ax):
    s = np.arange(1000)
    warm = 100
    lr = np.where(s < warm, s / warm, 0.5 * (1 + np.cos(np.pi * (s - warm) / (1000 - warm)))) * 3
    ax.plot(s, lr, color=C["blue"], lw=2)
    ax.axvspan(0, warm, color=C["amber"], alpha=0.15)
    ax.text(50, 3.2, "warmup", ha="center", fontsize=8, color=C["amber"])
    ax.text(560, 1.7, "cosine decay", fontsize=8, color=C["blue"])
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("training step")
    ax.set_ylabel("learning rate (×10⁻⁴)")


@fig("Bias-variance tradeoff", "Same 12 noisy points, three model sizes. Too simple misses the curve, about right follows it, too flexible chases the noise.", h=2.2, cols=3)
def _(axs):
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 1, 12))
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, 12)
    xs = np.linspace(0, 1, 300)
    for ax, deg, title, c in [(axs[0], 1, "underfit (too simple)", C["amber"]),
                              (axs[1], 3, "about right", C["green"]),
                              (axs[2], 11, "overfit (memorizes noise)", C["coral"])]:
        coef = np.polyfit(x, y, deg)
        ax.plot(xs, np.clip(np.polyval(coef, xs), -2.2, 2.2), color=c, lw=2)
        ax.scatter(x, y, s=14, color=C["ink"], zorder=3)
        ax.set_ylim(-2.2, 2.2)
        ax.set_title(title, color=c, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])


@fig("Residual connection", "The input skips around the layer and is added back, y = x + F(x). The layer only has to learn the change, and the learning signal gets a clear path backward.", h=2.0)
def _(ax):
    canvas(ax, (0, 10), (0, 3))
    box(ax, 0.3, 0.9, 1.3, 0.9, "x", C["ink"])
    box(ax, 3.6, 0.9, 2.4, 0.9, "layer F(x)", C["blue"])
    node(ax, 7.7, 1.35, 0.35, C["green"], "+", fs=13)
    box(ax, 8.6, 0.9, 1.2, 0.9, "y", C["ink"])
    arr(ax, 1.6, 1.35, 3.6, 1.35)
    arr(ax, 6.0, 1.35, 7.35, 1.35)
    arr(ax, 8.05, 1.35, 8.6, 1.35)
    ax.plot([0.95, 0.95, 7.7, 7.7], [1.8, 2.6, 2.6, 1.72], color=C["green"], lw=1.8)
    arr(ax, 7.7, 2.0, 7.7, 1.72, color=C["green"], lw=1.8)
    ax.text(4.3, 2.72, "skip connection: x passes straight through", ha="center", color=C["green"], fontsize=8)


@fig("Embeddings", "Words become points. Related words cluster, and the same direction (man to woman, king to queen) encodes the same relationship. Illustrative 2D projection.", h=2.6)
def _(ax):
    canvas(ax, (0, 8.5), (0.4, 3.6))
    pts = {"king": (3.0, 3.0), "queen": (3.0, 1.3), "man": (1.0, 2.9), "woman": (1.0, 1.2),
           "apple": (6.2, 2.6), "banana": (7.0, 2.0), "cherry": (6.3, 1.5)}
    for w, (x, y) in pts.items():
        c = C["teal"] if w in ("apple", "banana", "cherry") else C["blue"]
        ax.plot(x, y, "o", color=c, ms=7)
        ax.text(x + 0.13, y + 0.08, w, fontsize=9, color=c, fontweight="bold")
    for a, b in (("man", "woman"), ("king", "queen")):
        ax.annotate("", xy=pts[b], xytext=pts[a], arrowprops=dict(arrowstyle="-|>", color=C["purple"], lw=1.5, ls="--"))
    ax.text(2.0, 0.6, "same direction = same relationship", ha="center", fontsize=8, color=C["purple"])
    ax.text(6.5, 0.6, "fruit cluster together", ha="center", fontsize=8, color=C["teal"])


# --------------------------------------------------- Parts 2-3 origins and ML

@fig("The artificial neuron", "Each input is multiplied by its weight, everything is summed, and the neuron fires only if the total passes a threshold. Every later network is built from this unit.", h=2.4)
def _(ax):
    canvas(ax, (0, 10), (0, 4))
    for i, (y, w) in enumerate([(3.2, "w₁"), (2.0, "w₂"), (0.8, "w₃")]):
        node(ax, 0.8, y, 0.38, C["blue"], f"x{i + 1}")
        arr(ax, 1.2, y, 4.15, 2.0)
        ax.text(2.6, (y + 2.0) / 2 + 0.15, w, fontsize=9, color=C["purple"], fontweight="bold")
    node(ax, 4.6, 2.0, 0.5, C["amber"], "Σ", fs=14)
    arr(ax, 5.1, 2.0, 6.0, 2.0)
    box(ax, 6.0, 1.45, 1.8, 1.1, "", C["soft"])
    ax.plot([6.25, 6.9, 6.9, 7.55], [1.7, 1.7, 2.3, 2.3], color=C["ink"], lw=2)
    ax.text(6.9, 1.2, "threshold", ha="center", fontsize=8)
    arr(ax, 7.8, 2.0, 8.7, 2.0)
    node(ax, 9.2, 2.0, 0.42, C["green"], "0/1")


@fig("Perceptrons and the XOR problem", "AND can be split by one straight line. XOR cannot: no single line separates green from red, which is why one layer was not enough.", h=2.4, cols=2)
def _(axs):
    pts = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for ax, good, title in [(axs[0], {(1, 1)}, "AND: one line works"), (axs[1], {(0, 1), (1, 0)}, "XOR: no single line works")]:
        for p in pts:
            ax.plot(*p, "o", ms=14, color=C["green"] if p in good else C["coral"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.5, 1.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_title(title, fontweight="bold")
    xs = np.linspace(-0.5, 1.5, 10)
    axs[0].plot(xs, 1.5 - xs, color=C["ink"], lw=1.8)
    for off in (0.5, 1.5):
        axs[1].plot(xs, off - xs, color=C["grey"], lw=1.2, ls="--")
    axs[1].text(0.5, -0.38, "needs two lines (a hidden layer)", ha="center", fontsize=8, color=C["muted"])


def _layers(ax, sizes, xs, ytop=3.4, ybot=0.6, color=C["blue"], r=0.16, edges=True):
    pos = []
    for x, n in zip(xs, sizes):
        ys = np.linspace(ytop, ybot, n) if n > 1 else [(ytop + ybot) / 2]
        pos.append([(x, y) for y in ys])
    if edges:
        for a, b in zip(pos, pos[1:]):
            for p in a:
                for q in b:
                    ax.plot([p[0], q[0]], [p[1], q[1]], color=C["grey"], lw=0.5, alpha=0.7, zorder=0)
    for layer in pos:
        for (x, y) in layer:
            node(ax, x, y, r, color)
    return pos


@fig("Backpropagation", "Forward, the input flows through to a prediction and a loss. Backward, the chain rule sends each weight its share of the blame, so every weight updates at once.", h=2.6)
def _(ax):
    canvas(ax, (0, 10), (-0.4, 4.2))
    _layers(ax, [3, 4, 4, 2], [1.0, 3.2, 5.4, 7.6], ytop=3.3, ybot=0.7)
    box(ax, 8.5, 1.5, 1.3, 1.0, "loss", C["coral"])
    arr(ax, 0.8, 3.9, 8.9, 3.9, color=C["blue"], lw=2)
    ax.text(4.8, 4.05, "forward pass: compute prediction", ha="center", color=C["blue"], fontsize=8)
    arr(ax, 8.9, 0.05, 0.8, 0.05, color=C["coral"], lw=2)
    ax.text(4.8, -0.32, "backward pass: chain rule assigns each weight its gradient", ha="center", color=C["coral"], fontsize=8)


@fig("Multilayer perceptron (MLP)", "Layers of neurons, each connected to every neuron in the next layer. Bends between layers let the stack learn curved boundaries a single layer cannot.", h=2.4)
def _(ax):
    canvas(ax, (0, 10), (0.2, 3.9))
    _layers(ax, [3, 5, 5, 2], [1.3, 3.9, 6.5, 9.0], ytop=3.5, ybot=0.6)
    for x, t in [(1.3, "input"), (3.9, "hidden"), (6.5, "hidden"), (9.0, "output")]:
        ax.text(x, 3.78, t, ha="center", fontsize=8, color=C["muted"])


@fig("Convolutional neural network (CNN)", "One small filter slides across the whole image, producing a map of where its pattern appears. The same weights are reused at every position.", h=2.5)
def _(ax):
    canvas(ax, (0, 10), (0, 4))
    for i in range(6):
        for j in range(6):
            hl = 1 <= i <= 3 and 1 <= j <= 3
            ax.add_patch(Rectangle((0.3 + j * 0.5, 0.6 + i * 0.5), 0.48, 0.48, fc=C["amber"] if hl else C["soft"], ec="white"))
    ax.text(1.8, 3.75, "image (6×6)", ha="center", fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((4.4 + j * 0.5, 1.35 + i * 0.5), 0.48, 0.48, fc=C["purple"], ec="white"))
    ax.text(5.15, 3.0, "filter (3×3)", ha="center", fontsize=8)
    ax.text(5.15, 0.9, "same weights\nreused everywhere", ha="center", fontsize=7.5, color=C["muted"])
    arr(ax, 3.4, 1.9, 4.3, 1.9)
    for i in range(4):
        for j in range(4):
            hl = (i, j) == (1, 1)
            ax.add_patch(Rectangle((7.0 + j * 0.5, 0.9 + i * 0.5), 0.48, 0.48, fc=C["teal"] if hl else C["soft"], ec="white"))
    ax.text(8.0, 3.2, "feature map (4×4)", ha="center", fontsize=8)
    arr(ax, 6.0, 1.9, 6.9, 1.9)


@fig("Recurrent neural network (RNN)", "The same cell is reused at every step, passing a hidden memory forward. Information from early steps must survive many handoffs, which is where long-range memory fails.", h=2.4)
def _(ax):
    canvas(ax, (0, 10), (0, 4))
    words = ["The", "patient", "has", "a", "fever"]
    for i, w in enumerate(words):
        x = 1.0 + i * 1.95
        box(ax, x - 0.55, 1.5, 1.1, 0.9, f"h{i + 1}", C["blue"])
        ax.text(x, 0.55, w, ha="center", fontsize=8.5)
        arr(ax, x, 0.8, x, 1.5)
        if i < len(words) - 1:
            arr(ax, x + 0.55, 1.95, x + 1.4, 1.95, color=C["purple"], lw=1.8)
    ax.text(5.0, 3.0, "hidden state carries memory forward, one word at a time", ha="center", fontsize=8, color=C["purple"])


@fig("Support vector machine (SVM)", "Of all lines that separate the two classes, the SVM picks the one with the widest gap. The circled points closest to the boundary, the support vectors, fully decide it.", h=2.5)
def _(ax):
    a = np.array([[2.0, 1.5], [1.0, 2.5], [0.8, 1.0], [1.4, 0.6], [0.5, 1.8]])
    b = np.array([[3.0, 2.5], [2.0, 3.5], [4.0, 2.8], [3.5, 3.6], [4.3, 3.9]])
    ax.scatter(*a.T, color=C["blue"], s=30, zorder=3)
    ax.scatter(*b.T, color=C["coral"], s=30, zorder=3)
    xs = np.linspace(0, 5, 10)
    ax.set_aspect("equal")
    for off, st in ((0, "-"), (-1.0, "--"), (1.0, "--")):
        ax.plot(xs, -xs + 4.5 + off, color=C["ink"], ls=st, lw=1.6 if off == 0 else 1)
    for p in [(2.0, 1.5), (1.0, 2.5), (3.0, 2.5), (2.0, 3.5)]:
        ax.add_patch(Circle(p, 0.2, fill=False, ec=C["green"], lw=1.6))
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 4.4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(4.9, 0.25, "widest margin", ha="right", fontsize=8, color=C["ink"])


@fig("Decision trees", "Quinlan's classic play-tennis example: a learned flowchart of yes/no questions, readable by a person, ending in a decision at each leaf.", h=2.6)
def _(ax):
    canvas(ax, (0, 10), (0, 4))
    box(ax, 4.0, 3.15, 2.0, 0.7, "Outlook?", C["ink"])
    box(ax, 0.9, 1.75, 1.9, 0.7, "Humidity?", C["blue"])
    box(ax, 4.1, 1.75, 1.8, 0.7, "Play", C["green"])
    box(ax, 7.3, 1.75, 1.9, 0.7, "Wind?", C["blue"])
    for x, lab in [(0.3, "Don't"), (2.1, "Play")]:
        box(ax, x, 0.35, 1.4, 0.6, lab, C["coral"] if lab == "Don't" else C["green"])
    for x, lab in [(6.7, "Don't"), (8.5, "Play")]:
        box(ax, x, 0.35, 1.4, 0.6, lab, C["coral"] if lab == "Don't" else C["green"])
    for (x1, y1, x2, y2, t) in [(4.6, 3.15, 1.85, 2.45, "sunny"), (5.0, 3.15, 5.0, 2.45, "overcast"), (5.4, 3.15, 8.25, 2.45, "rain"),
                                (1.6, 1.75, 1.0, 0.95, "high"), (2.1, 1.75, 2.8, 0.95, "normal"),
                                (7.9, 1.75, 7.4, 0.95, "strong"), (8.6, 1.75, 9.2, 0.95, "weak")]:
        arr(ax, x1, y1, x2, y2)
        ax.text((x1 + x2) / 2 + 0.1, (y1 + y2) / 2, t, fontsize=7.5, color=C["muted"])


@fig("Q-learning", "The reinforcement learning loop. The agent acts, the environment answers with a new state and a reward, and the agent updates how good that action was.", h=2.3)
def _(ax):
    canvas(ax, (0, 10), (0, 3.4))
    box(ax, 0.8, 1.1, 2.6, 1.2, "agent\n(learns Q values)", C["blue"])
    box(ax, 6.6, 1.1, 2.6, 1.2, "environment", C["teal"])
    arr(ax, 3.4, 2.05, 6.6, 2.05, color=C["purple"], lw=2)
    ax.text(5.0, 2.25, "action", ha="center", color=C["purple"], fontweight="bold")
    arr(ax, 6.6, 1.35, 3.4, 1.35, color=C["amber"], lw=2)
    ax.text(5.0, 0.9, "new state + reward", ha="center", color=C["amber"], fontweight="bold")


@fig("k-means clustering", "Unlabeled points get grouped around centers (crosses) that keep moving until every point belongs to its nearest center.", h=2.4)
def _(ax):
    rng = np.random.default_rng(7)
    cents = np.array([[1, 1], [4, 1.5], [2.5, 4]])
    cols = [C["blue"], C["teal"], C["coral"]]
    for c, col in zip(cents, cols):
        pts = c + rng.normal(0, 0.45, (25, 2))
        ax.scatter(*pts.T, s=12, color=col, alpha=0.8)
        ax.plot(*c, "X", color=C["ink"], ms=11)
    ax.set_xticks([])
    ax.set_yticks([])


@fig("Principal component analysis (PCA)", "PCA finds the direction the data spreads most (long arrow), then the next one at a right angle. Keeping only the first loses little information here.", h=2.4)
def _(ax):
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 1, (200, 2)) @ np.array([[2.0, 0.0], [0.0, 0.45]])
    th = np.deg2rad(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = pts @ R.T
    ax.scatter(*pts.T, s=8, color=C["grey"])
    ax.set_aspect("equal")
    for v, s, col, lab in [(R[:, 0], 2.6, C["coral"], "1st component"), (R[:, 1], 0.9, C["blue"], "2nd")]:
        ax.annotate("", xy=v * s, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
        ax.text(*(v * s * 1.08), lab, color=col, fontsize=8.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
