from diagrams import *  # noqa: F401,F403  (helpers, palette, registry)
from diagrams import C, REG, OUT, arr, box, canvas, fig, node, slug, _layers
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle


# ---------------------------------------------- Parts 4-5 deep learning, transformers

@fig("Attention", "Before attention, the whole sentence was squeezed through one vector. With attention, each output word looks back at every input word, weighting the relevant ones (thicker lines).", h=2.5, cols=2)
def _(axs):
    src = ["the", "black", "cat", "sleeps"]
    for ax in axs:
        canvas(ax, (0, 10), (0, 4))
    a, b = axs
    for i, w in enumerate(src):
        box(a, 0.3 + i * 1.15, 0.4, 1.05, 0.6, w, C["blue"], fs=7.5)
        arr(a, 0.8 + i * 1.15, 1.0, 5.1, 2.0, lw=0.8)
    node(a, 5.4, 2.1, 0.3, C["coral"])
    a.text(5.4, 2.65, "one vector\n(bottleneck)", ha="center", fontsize=7.5, color=C["coral"])
    box(a, 6.8, 1.8, 2.6, 0.6, "le chat noir…", C["teal"], fs=7.5)
    arr(a, 5.7, 2.1, 6.8, 2.1)
    a.set_title("seq2seq without attention", color=C["coral"], fontweight="bold")
    for i, w in enumerate(src):
        box(b, 0.3 + i * 2.3, 0.4, 1.9, 0.6, w, C["blue"], fs=7.5)
    box(b, 3.2, 3.0, 3.0, 0.6, 'writing "noir"', C["teal"], fs=7.5)
    for i, wt in enumerate([0.05, 0.8, 0.1, 0.05]):
        b.plot([1.25 + i * 2.3, 4.7], [1.0, 3.0], color=C["purple"], lw=0.6 + wt * 6, alpha=0.85, zorder=0)
    b.set_title("with attention", color=C["green"], fontweight="bold")


@fig("Self-attention: queries, keys and values", "Each row is one word's attention over the words before it (a causal model cannot look ahead). The row for 'it' puts most of its weight on 'cat'. Illustrative weights.", h=2.9)
def _(ax):
    toks = ["The", "cat", "sat", "because", "it", "was", "tired"]
    n = len(toks)
    rng = np.random.default_rng(4)
    W = np.tril(rng.uniform(0.2, 1.0, (n, n)))
    W[4] = [0.04, 0.78, 0.05, 0.03, 0.10, 0, 0]
    W = W / W.sum(1, keepdims=True)
    ax.imshow(np.where(np.tril(np.ones((n, n))) > 0, W, np.nan), cmap="Purples", vmin=0, vmax=0.8)
    ax.set_xticks(range(n), toks, rotation=35)
    ax.set_yticks(range(n), toks)
    ax.set_xlabel("attending to (keys)")
    ax.set_ylabel("word doing the looking (queries)")
    ax.add_patch(Rectangle((-0.5, 3.5), n, 1, fill=False, ec=C["coral"], lw=2))


@fig("The transformer", "One transformer layer: attention lets tokens share information, the MLP processes each token, and residual adds keep a clean path through. Real models stack dozens of these.", h=2.6)
def _(ax):
    canvas(ax, (0, 10.4), (0, 3.6))
    box(ax, 0.1, 1.3, 1.3, 1.0, "tokens", C["ink"], fs=7.5)
    box(ax, 1.7, 1.3, 1.6, 1.0, "embedding\n+ position", C["blue"], fs=7.5)
    ax.add_patch(Rectangle((3.6, 0.55), 4.6, 2.5, fill=False, ec=C["purple"], lw=1.4, ls="--"))
    ax.text(5.9, 3.2, "× N layers", ha="center", color=C["purple"], fontweight="bold")
    box(ax, 3.8, 1.3, 1.6, 1.0, "multi-head\nattention", C["teal"], fs=7.5)
    box(ax, 6.4, 1.3, 1.6, 1.0, "MLP", C["amber"], fs=8)
    for x in (5.6, 8.15):
        node(ax, x + 0.05, 1.8, 0.2, C["green"], "+", fs=9)
    box(ax, 8.6, 1.3, 1.7, 1.0, "next-token\nprobabilities", C["coral"], fs=7.5)
    for x1, x2 in [(1.4, 1.7), (3.3, 3.8), (5.4, 5.45), (5.85, 6.4), (8.0, 7.95), (8.4, 8.6)]:
        arr(ax, x1, 1.8, x2, 1.8)
    ax.plot([3.55, 3.55, 5.65, 5.65], [1.8, 0.8, 0.8, 1.6], color=C["green"], lw=1.2)
    ax.plot([6.1, 6.1, 8.2, 8.2], [1.8, 0.8, 0.8, 1.6], color=C["green"], lw=1.2)
    ax.text(5.9, 0.3, "residual paths", ha="center", fontsize=7.5, color=C["green"])


@fig("Multi-head attention", "Different heads learn different patterns on the same sentence: one looks at the previous word, one at the first word, one locally, one broadly. Their outputs are concatenated. Illustrative.", h=2.0, cols=4)
def _(axs):
    n = 6
    pats = {"previous word": np.eye(n, k=-1) + np.eye(n) * 0.15,
            "first word": np.column_stack([np.ones(n)] + [np.zeros(n)] * (n - 1)) + 0.05,
            "local window": sum(np.eye(n, k=-k) for k in range(3)),
            "broad context": np.ones((n, n))}
    for ax, (t, m) in zip(axs, pats.items()):
        m = np.tril(m) + 1e-9
        m = m / m.sum(1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(t, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])


@fig("RoPE (rotary position embeddings)", "The same vector is rotated by an angle that grows with position. Two words three positions apart always differ by the same angle, so attention sees relative distance.", h=2.4)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-1.5, 1.5), (-1.25, 1.35))
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=C["grey"], lw=0.8))
    cols = [C["blue"], C["teal"], C["green"], C["amber"], C["coral"]]
    for m in range(5):
        th = np.deg2rad(15 + m * 32)
        ax.annotate("", xy=(np.cos(th), np.sin(th)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=cols[m], lw=2))
        ax.text(1.15 * np.cos(th), 1.15 * np.sin(th), f"pos {m}", color=cols[m], ha="center", va="center", fontsize=8, fontweight="bold")


@fig("Mixture of experts (sparsely gated)", "A router sends each token to just two of eight experts. The model holds all eight experts' knowledge but pays compute for only two.", h=2.4)
def _(ax):
    canvas(ax, (0, 10), (-0.5, 4))
    box(ax, 0.2, 1.6, 1.3, 0.8, "token", C["ink"])
    box(ax, 2.1, 1.6, 1.5, 0.8, "router", C["purple"])
    arr(ax, 1.5, 2.0, 2.1, 2.0)
    chosen = {2: 0.7, 5: 0.3}
    for i in range(8):
        y = 3.55 - i * 0.47
        on = i in chosen
        box(ax, 4.6, y - 0.18, 1.6, 0.36, f"expert {i + 1}", C["teal"] if on else C["grey"], fs=7)
        if on:
            arr(ax, 3.6, 2.0, 4.6, y, color=C["teal"], lw=1.8)
            ax.text(4.0, (2.0 + y) / 2 + 0.12, f"{chosen[i]}", fontsize=7.5, color=C["teal"])
            arr(ax, 6.2, y, 7.6, 2.0, color=C["teal"], lw=1.8)
    box(ax, 7.6, 1.6, 2.1, 0.8, "weighted sum", C["green"], fs=7.5)
    ax.text(5.4, -0.35, "grey experts stay idle for this token", ha="center", fontsize=7.5, color=C["muted"])


def _picture(n=32):
    yy, xx = np.mgrid[0:n, 0:n]
    img = np.zeros((n, n))
    img[(xx - 16) ** 2 + (yy - 16) ** 2 < 140] = 1.0
    img[(xx - 11) ** 2 + (yy - 12) ** 2 < 6] = 0
    img[(xx - 21) ** 2 + (yy - 12) ** 2 < 6] = 0
    img[(yy > 18) & (yy < 22) & (abs(xx - 16) < 6)] = 0
    return img


@fig("Denoising diffusion (DDPM)", "Forward: noise is added step by step until only static remains. The network learns to predict that noise, so generation runs the chain backward, sculpting an image out of static.", h=1.9, cols=5)
def _(axs):
    img = _picture()
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, img.shape)
    for ax, a in zip(axs, [1.0, 0.8, 0.5, 0.25, 0.0]):
        ax.imshow(np.sqrt(a) * img + np.sqrt(1 - a) * noise, cmap="magma")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{round((1 - a) * 100)}% noise", fontsize=8)
    axs[0].set_xlabel("clean", fontsize=8)
    axs[-1].set_xlabel("pure noise", fontsize=8)


@fig("Scaling laws", "On log-log axes, loss falls in a straight line as compute grows, which is what let labs predict a big model's quality before training it. Illustrative exponent.", h=2.3)
def _(ax):
    c = np.logspace(18, 25, 40)
    loss = 12 * c ** -0.05
    rng = np.random.default_rng(2)
    ax.loglog(c, loss, color=C["blue"], lw=2)
    pts = np.logspace(18.5, 24.5, 8)
    ax.loglog(pts, 12 * pts ** -0.05 * np.exp(rng.normal(0, 0.012, 8)), "o", color=C["coral"])
    from matplotlib.ticker import FormatStrFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.8, 1.0, 1.2])
    ax.set_xlabel("training compute (FLOPs)")
    ax.set_ylabel("loss")


@fig("Generative adversarial network (GAN)", "The generator turns random noise into fakes; the discriminator tries to tell fakes from real images. Each one's mistakes become the other's training signal.", h=2.3)
def _(ax):
    canvas(ax, (0, 10), (0, 3.5))
    box(ax, 0.1, 1.3, 1.2, 0.9, "noise", C["grey"])
    box(ax, 1.9, 1.3, 1.8, 0.9, "generator", C["purple"])
    box(ax, 4.3, 1.3, 1.4, 0.9, "fake", C["coral"])
    box(ax, 4.3, 2.55, 1.4, 0.8, "real", C["green"])
    box(ax, 6.4, 1.8, 2.0, 0.9, "discriminator", C["blue"])
    box(ax, 8.9, 1.85, 1.0, 0.8, "real or\nfake?", C["ink"], fs=7)
    for (a, b, c, d) in [(1.3, 1.75, 1.9, 1.75), (3.7, 1.75, 4.3, 1.75), (5.7, 1.75, 6.4, 2.1), (5.7, 2.95, 6.4, 2.45), (8.4, 2.25, 8.9, 2.25)]:
        arr(ax, a, b, c, d)
    arr(ax, 7.4, 1.8, 2.8, 1.3, color=C["amber"], rad=-0.35, ls="--")
    ax.text(5.1, 0.3, "feedback: how to fool the discriminator better", ha="center", fontsize=7.5, color=C["amber"])


@fig("Autoencoders and sparse autoencoders", "Squeeze the input through a narrow bottleneck, then rebuild it. To rebuild well, the code has to keep what matters most.", h=2.2)
def _(ax):
    canvas(ax, (0, 10), (0, 3.2))
    ax.add_patch(Polygon([[1, 0.2], [1, 3.0], [4.2, 2.0], [4.2, 1.2]], fc=C["blue"], ec="white"))
    ax.add_patch(Rectangle((4.3, 1.2), 1.4, 0.8, fc=C["amber"], ec="white"))
    ax.add_patch(Polygon([[5.8, 1.2], [5.8, 2.0], [9.0, 3.0], [9.0, 0.2]], fc=C["teal"], ec="white"))
    ax.text(2.4, 1.6, "encoder", color="white", ha="center", fontweight="bold")
    ax.text(5.0, 1.6, "code", color="white", ha="center", fontweight="bold")
    ax.text(7.6, 1.6, "decoder", color="white", ha="center", fontweight="bold")
    ax.text(0.6, 1.6, "input", ha="right", fontsize=8)
    ax.text(9.15, 1.6, "rebuilt\ninput", ha="left", fontsize=8)


@fig("Vision transformer (ViT)", "Cut the image into patches, line them up like words, and feed them to a standard transformer.", h=2.2)
def _(ax):
    canvas(ax, (0, 10), (0, 3.2))
    rng = np.random.default_rng(5)
    cols = [C["blue"], C["teal"], C["amber"], C["coral"], C["purple"], C["green"]]
    cs = [cols[rng.integers(6)] for _ in range(9)]
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((0.3 + j * 0.62, 0.6 + (2 - i) * 0.62), 0.6, 0.6, fc=cs[i * 3 + j], ec="white", lw=2))
    ax.text(1.2, 0.25, "image, 3×3 patches", ha="center", fontsize=7.5)
    arr(ax, 2.4, 1.5, 3.0, 1.5)
    for k in range(9):
        ax.add_patch(Rectangle((3.1 + k * 0.42, 1.3), 0.38, 0.4, fc=cs[k], ec="white"))
    ax.text(5.0, 0.95, "a sequence of patch tokens", ha="center", fontsize=7.5)
    arr(ax, 6.9, 1.5, 7.5, 1.5)
    box(ax, 7.5, 1.05, 2.3, 0.9, "transformer", C["ink"])


@fig("CLIP", "Each image is compared with each caption. Training pushes matching pairs (the diagonal) to high similarity and every mismatch to low similarity. Illustrative values.", h=2.6)
def _(ax):
    caps = ["a dog on grass", "an X-ray of a chest", "a red car", "a bowl of soup"]
    imgs = ["dog photo", "chest X-ray", "car photo", "soup photo"]
    rng = np.random.default_rng(6)
    M = rng.uniform(0.05, 0.25, (4, 4))
    np.fill_diagonal(M, [0.92, 0.88, 0.9, 0.86])
    ax.imshow(M, cmap="Greens", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.5 else C["ink"])
    ax.set_xticks(range(4), caps, rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(4), imgs, fontsize=7.5)


@fig("Retrieval-augmented generation (RAG)", "The question is turned into a vector, the closest passages are fetched from the document store, and the model answers with those passages in front of it.", h=2.0)
def _(ax):
    canvas(ax, (0, 10.5), (0, 2.6))
    steps = [("question", C["ink"]), ("embed", C["blue"]), ("vector\nstore", C["purple"]), ("top-k\npassages", C["teal"]), ("LLM", C["amber"]), ("grounded\nanswer", C["green"])]
    for i, (t, col) in enumerate(steps):
        box(ax, 0.1 + i * 1.75, 0.8, 1.45, 1.0, t, col, fs=7.5)
        if i:
            arr(ax, 0.1 + i * 1.75 - 0.3, 1.3, 0.1 + i * 1.75, 1.3)


@fig("Subword tokenization (BPE)", "Byte-pair encoding builds a vocabulary by merging the most frequent pairs, so common words stay whole and rare words split into familiar pieces. Real splits depend on the trained vocabulary.", h=1.9)
def _(ax):
    canvas(ax, (0, 10), (0, 2.6))
    rows = [("tokenization", ["token", "ization"]), ("antidisestablishment", ["anti", "dis", "establish", "ment"]), ("the", ["the"])]
    for r, (word, pieces) in enumerate(rows):
        y = 2.05 - r * 0.8
        ax.text(0.2, y, word, fontsize=9, va="center", fontweight="bold")
        x = 4.0
        for p, col in zip(pieces, [C["blue"], C["teal"], C["amber"], C["purple"]]):
            w = 0.28 + 0.13 * len(p)
            box(ax, x, y - 0.25, w, 0.5, p, col, fs=7.5)
            x += w + 0.1
        arr(ax, 3.2, y, 3.9, y)


# ------------------------------------------------------------ Part 6 LLM era

@fig("LoRA", "Instead of updating a full 4096×4096 matrix, train two thin matrices whose product has the same shape. At rank 16 that is 131,072 trainable numbers instead of 16.8 million, a 99.2% cut.", h=2.5)
def _(ax):
    canvas(ax, (0, 10), (0, 3.6))
    ax.add_patch(Rectangle((0.3, 0.4), 2.8, 2.8, fc=C["grey"], ec="white"))
    ax.text(1.7, 1.95, "W\n4096 × 4096", ha="center", va="center", color="white", fontweight="bold")
    ax.text(1.7, 0.15, "frozen, 16.8M", ha="center", fontsize=7.5)
    ax.text(3.55, 1.8, "+", fontsize=20, ha="center", va="center", color=C["ink"])
    ax.add_patch(Rectangle((4.1, 0.4), 0.35, 2.8, fc=C["green"], ec="white"))
    ax.text(4.27, 3.35, "B", ha="center", fontweight="bold", color=C["green"])
    ax.text(4.27, 0.15, "4096×16", ha="center", fontsize=7)
    ax.text(4.9, 1.8, "×", fontsize=16, ha="center", va="center")
    ax.add_patch(Rectangle((5.3, 1.65), 2.8, 0.35, fc=C["green"], ec="white"))
    ax.text(6.7, 2.2, "A  (16×4096)", ha="center", fontweight="bold", color=C["green"])
    ax.text(9.0, 1.8, "trainable:\n131,072\n(0.78%)", ha="center", va="center", fontsize=8.5, color=C["green"], fontweight="bold")


@fig("InstructGPT and RLHF", "The three stages: copy good examples, learn what people prefer, then optimize the model toward those preferences while a KL penalty keeps it close to where it started.", h=2.1)
def _(ax):
    canvas(ax, (0, 10), (0, 2.6))
    for i, (t, sub, col) in enumerate([("1  supervised\nfine-tuning", "learn from written examples", C["blue"]),
                                        ("2  reward\nmodel", "learn which answer people prefer", C["purple"]),
                                        ("3  RL with\nPPO + KL", "chase the reward, stay near start", C["amber"])]):
        box(ax, 0.2 + i * 3.35, 1.0, 2.8, 1.2, t, col, fs=8)
        ax.text(1.6 + i * 3.35, 0.6, sub, ha="center", fontsize=7.5, color=C["muted"])
        if i:
            arr(ax, i * 3.35 - 0.15, 1.6, 0.2 + i * 3.35, 1.6)


@fig("DPO (direct preference optimization)", "For each prompt, push the chosen answer's probability up and the rejected one's down, both measured against a frozen reference model. No reward model, no RL loop.", h=2.2)
def _(ax):
    canvas(ax, (0, 10), (0, 3.2))
    box(ax, 0.2, 1.2, 1.8, 0.9, "prompt", C["ink"])
    box(ax, 3.0, 2.0, 3.0, 0.8, "chosen answer", C["green"])
    box(ax, 3.0, 0.4, 3.0, 0.8, "rejected answer", C["coral"])
    arr(ax, 2.0, 1.65, 3.0, 2.4)
    arr(ax, 2.0, 1.65, 3.0, 0.8)
    ax.annotate("", xy=(6.7, 2.95), xytext=(6.7, 2.05), arrowprops=dict(arrowstyle="-|>", color=C["green"], lw=2.5))
    ax.annotate("", xy=(6.7, 0.3), xytext=(6.7, 1.2), arrowprops=dict(arrowstyle="-|>", color=C["coral"], lw=2.5))
    ax.text(7.0, 2.45, "raise probability", color=C["green"], fontsize=8.5, fontweight="bold")
    ax.text(7.0, 0.7, "lower probability", color=C["coral"], fontsize=8.5, fontweight="bold")
    ax.text(8.0, 1.6, "relative to a frozen\nreference model", ha="center", fontsize=7.5, color=C["muted"])


@fig("GRPO", "Six answers to one question, scored 1 if correct. Each answer's advantage is its reward minus the group average, divided by the spread: correct answers get pushed up, wrong ones down.", h=2.2, cols=2)
def _(axs):
    r = np.array([1, 0, 1, 0, 0, 0], float)
    adv = (r - r.mean()) / r.std()
    lab = [f"#{i + 1}" for i in range(6)]
    axs[0].bar(lab, r, color=[C["green"] if v else C["coral"] for v in r])
    axs[0].set_title("rewards (1 = correct)")
    axs[0].set_ylim(0, 1.3)
    axs[1].bar(lab, adv, color=[C["green"] if v > 0 else C["coral"] for v in adv])
    axs[1].axhline(0, color=C["muted"], lw=0.7)
    axs[1].set_ylim(-1.4, 2.0)
    axs[1].set_title("advantages (r − mean) / std")
    for i, v in enumerate(adv):
        axs[1].text(i, v + (0.08 if v > 0 else -0.32), f"{v:+.2f}", ha="center", fontsize=7.5)


@fig("Toy Models of Superposition", "Five features squeezed into a space with only two dimensions, each a different direction. It works because features rarely fire together, at the cost of slight interference.", h=2.4)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-1.6, 1.6), (-1.3, 1.35))
    cols = [C["blue"], C["teal"], C["amber"], C["coral"], C["purple"]]
    for k, (t, col) in enumerate(zip(["fever", "Python", "French", "plural", "anger"], cols)):
        th = np.pi / 2 + 2 * np.pi * k / 5
        ax.annotate("", xy=(np.cos(th), np.sin(th)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.text(1.2 * np.cos(th), 1.2 * np.sin(th), t, ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")


@fig("Sparse autoencoder (SAE)", "A neuron-level signal is dense and tangled: many values, none readable. The SAE rewrites it as a much wider list where only a few features are on, each with a meaning. Illustrative.", h=2.3, cols=2)
def _(axs):
    rng = np.random.default_rng(9)
    axs[0].bar(range(16), rng.normal(0, 0.6, 16), color=C["grey"])
    axs[0].set_title("dense activations (16 neurons)")
    axs[0].set_xticks([])
    f = np.zeros(64)
    f[[9, 30, 51]] = [1.6, 1.1, 0.8]
    axs[1].bar(range(64), f, color=[C["purple"] if v else C["soft"] for v in f])
    axs[1].set_title("sparse features (64, only 3 on)")
    axs[1].set_xticks([])
    for i, t in zip([9, 30, 51], ["medical", "dosage", "question"]):
        axs[1].text(i, f[i] + 0.06, t, ha="center", fontsize=7, color=C["purple"], fontweight="bold")
    axs[1].set_ylim(0, 2.0)


@fig("Induction heads", "Seeing 'Harry' again, one head finds where 'Harry' appeared before; the induction head copies the word that followed it, predicting 'Potter'. This is in-context copying.", h=2.0)
def _(ax):
    canvas(ax, (0, 10), (0, 2.6))
    toks = ["Harry", "Potter", "went", "to", "school", ".", "Harry", "?"]
    xs = [0.3 + i * 1.2 for i in range(len(toks))]
    for x, t in zip(xs, toks):
        box(ax, x, 0.5, 1.05, 0.6, t, C["coral"] if t == "?" else (C["blue"] if t in ("Harry", "Potter") else C["grey"]), fs=7.5)
    arr(ax, xs[6] + 0.5, 1.15, xs[1] + 0.5, 1.15, color=C["purple"], rad=0.35, lw=1.6)
    ax.text(4.6, 2.3, "attend to the token after the earlier 'Harry', then copy it: predict 'Potter'", ha="center", fontsize=8, color=C["purple"])


@fig("KV cache", "Keys and values for earlier tokens are stored, so each new token computes only its own column. The cache grows with every token, which is why long contexts are expensive.", h=2.0)
def _(ax):
    canvas(ax, (0, 10), (0, 2.6))
    for j in range(6):
        new = j == 5
        for r, lab in enumerate(["K", "V"]):
            ax.add_patch(Rectangle((1.4 + j * 1.3, 1.4 - r * 0.75), 1.2, 0.65, fc=C["amber"] if new else C["grey"], ec="white"))
            ax.text(2.0 + j * 1.3, 1.72 - r * 0.75, f"{lab}{j + 1}", ha="center", va="center", color="white", fontweight="bold")
    ax.text(0.9, 1.72, "keys", ha="right", fontsize=8)
    ax.text(0.9, 0.97, "values", ha="right", fontsize=8)
    ax.text(4.6, 2.35, "cached from earlier steps", ha="center", fontsize=8, color=C["muted"])
    ax.text(8.5, 2.35, "computed now", ha="center", fontsize=8, color=C["amber"], fontweight="bold")


@fig("Lost in the middle", "Accuracy is highest when the needed fact sits at the start or end of a long input and dips when it is buried in the middle. Illustrative shape of the reported U-curve.", h=2.2)
def _(ax):
    pos = np.linspace(0, 1, 50)
    acc = 0.55 + 0.25 * (2 * pos - 1) ** 2
    ax.plot(pos * 100, acc * 100, color=C["coral"], lw=2.5)
    ax.set_xlabel("position of the relevant document in the context (%)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(45, 85)


@fig("Test-time compute and o1", "Letting a reasoning model think longer before answering raises accuracy, a scaling axis that does not need a bigger model. Illustrative curve.", h=2.2)
def _(ax):
    t = np.logspace(2, 5, 50)
    ax.semilogx(t, 20 + 55 / (1 + np.exp(-2.2 * (np.log10(t) - 3.2))), color=C["blue"], lw=2.5)
    ax.set_xlabel("thinking tokens per problem (log scale)")
    ax.set_ylabel("accuracy (%)")


@fig("ReAct", "The agent loop: think about what to do, take an action such as a search, read what came back, and think again until it can answer.", h=2.3)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-2.4, 2.4), (-1.6, 1.6))
    for t, th, col in [("Thought", 90, C["blue"]), ("Action", -30, C["amber"]), ("Observation", 210, C["teal"])]:
        x, y = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        node(ax, x, y, 0.62, col, t, fs=6.3)
    for a, b in [(90, -30), (-30, 210), (210, 90)]:
        p = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        q = np.array([np.cos(np.deg2rad(b)), np.sin(np.deg2rad(b))])
        arr(ax, *(p + (q - p) * 0.35), *(p + (q - p) * 0.65), lw=2, rad=-0.2)


@fig("Model Context Protocol (MCP)", "One standard plug. The AI app speaks MCP once, and any tool or data source wrapped as an MCP server connects the same way.", h=2.5)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-3.2, 3.2), (-1.9, 1.9))
    for k, (t, col) in enumerate([("files", C["blue"]), ("GitHub", C["purple"]), ("database", C["teal"]),
                                  ("web search", C["amber"]), ("calendar", C["coral"]), ("PubMed", C["green"])]):
        th = 2 * np.pi * k / 6 + np.pi / 6
        x, y = 2.35 * np.cos(th), 1.45 * np.sin(th)
        ax.plot([0, x * 0.8], [0, y * 0.8], color=C["grey"], lw=1.2, zorder=0)
        box(ax, x - 0.6, y - 0.25, 1.2, 0.5, t, col, fs=7)
    box(ax, -0.95, -0.4, 1.9, 0.8, "AI app\n(MCP client)", C["ink"], fs=7.5)


@fig("Quantization: GPTQ, AWQ, GGUF", "Weights are spread smoothly (bars). 4-bit storage allows only 16 values (lines), so every weight snaps to its nearest allowed value. Memory drops fourfold from 16-bit.", h=2.2)
def _(ax):
    rng = np.random.default_rng(11)
    w = rng.normal(0, 1, 20000)
    ax.hist(w, bins=120, color=C["blue"], alpha=0.55)
    for v in np.linspace(-3, 3, 16):
        ax.axvline(v, color=C["coral"], lw=1)
    ax.set_xlabel("weight value")
    ax.set_yticks([])


# ------------------------------------------------------------ Part 7 frontier

@fig("DeepSeek-R1", "R1-Zero's AIME 2024 pass@1 during RL training. Start (15.6%) and end (77.9%) values are from DeepSeek's paper; the curve between them is an illustrative shape.", h=2.2)
def _(ax):
    s = np.linspace(0, 1, 60)
    ax.plot(s * 100, 15.6 + (77.9 - 15.6) * (1 - np.exp(-3.4 * s)) / (1 - np.exp(-3.4)), color=C["purple"], lw=2.5)
    ax.plot([0, 100], [15.6, 77.9], "o", color=C["ink"])
    ax.text(2, 19, "15.6%", fontsize=8)
    ax.text(88, 72, "77.9%", fontsize=8)
    ax.set_xlabel("RL training progress (%)")
    ax.set_ylabel("AIME 2024 pass@1 (%)")


@fig("Circuit tracing and attribution graphs", "Anthropic's two-hop example: asked for the capital of the state containing Dallas, the model internally activates 'Texas', then 'say a capital', then outputs 'Austin'. Simplified.", h=2.2)
def _(ax):
    canvas(ax, (0, 10), (0, 3))
    box(ax, 0.2, 1.9, 1.6, 0.6, '"Dallas"', C["ink"], fs=7.5)
    box(ax, 0.2, 0.6, 1.6, 0.6, '"capital"', C["ink"], fs=7.5)
    box(ax, 3.0, 1.9, 1.8, 0.6, "Texas", C["purple"], fs=8)
    box(ax, 3.0, 0.6, 1.8, 0.6, "say a capital", C["purple"], fs=7.5)
    box(ax, 5.9, 1.25, 1.9, 0.6, "say Austin", C["teal"], fs=7.5)
    box(ax, 8.6, 1.25, 1.2, 0.6, "Austin", C["green"], fs=8)
    for a in [(1.8, 2.2, 3.0, 2.2), (1.8, 0.9, 3.0, 0.9), (4.8, 2.2, 5.9, 1.55), (4.8, 0.9, 5.9, 1.55), (7.8, 1.55, 8.6, 1.55)]:
        arr(ax, *a, color=C["purple"], lw=1.6)
    ax.text(3.9, 2.7, "internal features", ha="center", fontsize=7.5, color=C["purple"])


@fig("Diffusion language models: LLaDA and Mercury", "Autoregressive models fill one position per step, left to right. Diffusion models start fully masked and refine every position in parallel over a few steps.", h=2.3, cols=2)
def _(axs):
    words = ["the", "drug", "lowers", "blood", "pressure"]
    for ax in axs:
        canvas(ax, (0, 6), (0, 4))
    for step in range(4):
        for i, w in enumerate(words):
            filled = i <= step
            box(axs[0], 0.2 + i * 1.15, 3.1 - step * 0.85, 1.05, 0.6, w if filled else "·", C["blue"] if filled else C["soft"], fs=7, tc="white" if filled else C["muted"])
    axs[0].set_title("autoregressive: one word per step", fontweight="bold", color=C["blue"])
    reveal = [set(), {1, 4}, {0, 1, 3, 4}, {0, 1, 2, 3, 4}]
    for step, rv in enumerate(reveal):
        for i, w in enumerate(words):
            on = i in rv
            box(axs[1], 0.2 + i * 1.15, 3.1 - step * 0.85, 1.05, 0.6, w if on else "[mask]", C["teal"] if on else C["soft"], fs=6.5, tc="white" if on else C["muted"])
    axs[1].set_title("diffusion: refine all at once", fontweight="bold", color=C["teal"])


@fig("The lethal trifecta", "Any one or two of these is manageable. All three at once lets an injection hidden in untrusted content send your private data out through the agent itself.", h=2.6)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-2.6, 2.6), (-2.2, 2.2))
    for (x, y, t, col) in [(-0.7, 0.45, "private\ndata", C["blue"]), (0.7, 0.45, "untrusted\ncontent", C["amber"]), (0, -0.75, "can send\ndata out", C["purple"])]:
        ax.add_patch(Circle((x, y), 1.15, fc=col, alpha=0.35, ec=col, lw=1.5))
        ax.text(x * 1.75, y * 1.75 + (0.15 if y > 0 else -0.15), t, ha="center", va="center", fontsize=8, fontweight="bold", color=col)
    ax.text(0, 0.05, "danger", ha="center", va="center", fontsize=9, fontweight="bold", color=C["coral"])


@fig("Loops and graphs", "The graph decides which path runs. Paths with something real to check get a loop that retries until the check passes; a path with nothing checkable goes straight to a person.", h=2.6)
def _(ax):
    canvas(ax, (0, 10), (-0.3, 3.8))
    box(ax, 4.0, 2.9, 2.0, 0.7, "classify", C["ink"])
    for x, t, col, loop in [(0.5, "billing loop", C["blue"], True), (4.0, "technical loop", C["teal"], True), (7.5, "escalate", C["grey"], False)]:
        box(ax, x, 1.5, 2.0, 0.7, t, col, fs=7.5)
        arr(ax, 5.0, 2.9, x + 1.0, 2.2)
        if loop:
            arr(ax, x + 1.6, 1.5, x + 0.4, 1.5, color=C["amber"], rad=-1.2, lw=1.4)
            ax.text(x + 1.0, 0.0, "retry until check passes", ha="center", fontsize=7, color=C["amber"])
    ax.text(8.5, 0.75, "nothing to check:\nno loop, a human", ha="center", fontsize=7, color=C["muted"])


@fig("Harness engineering", "The model sits at the center, but reliability comes from the harness around it: tools and permissions, memory and context, retries and checkpoints, sandboxing and evals.", h=2.6)
def _(ax):
    ax.set_aspect("equal")
    canvas(ax, (-2.7, 2.7), (-2.1, 2.1))
    ax.add_patch(Circle((0, 0), 1.95, fc=C["soft"], ec=C["teal"], lw=2))
    node(ax, 0, 0, 0.6, C["purple"], "model", fs=9)
    for k, t in enumerate(["tools", "permissions", "memory", "context", "retries", "checkpoints", "sandbox", "evals"]):
        th = 2 * np.pi * k / 8
        ax.text(1.32 * np.cos(th), 1.32 * np.sin(th), t, ha="center", va="center", fontsize=7.5, color=C["teal"], fontweight="bold")


@fig("Orchestrator-workers and multi-agent systems", "A lead agent splits the job, each worker sees only its own narrow slice, and the lead combines the results.", h=2.3)
def _(ax):
    canvas(ax, (0, 10), (0, 3.4))
    box(ax, 0.2, 1.3, 1.9, 0.9, "orchestrator", C["ink"], fs=7.5)
    for i, (t, col) in enumerate([("search worker", C["blue"]), ("analysis worker", C["teal"]), ("writing worker", C["amber"])]):
        y = 2.55 - i * 1.05
        box(ax, 3.7, y - 0.3, 2.3, 0.6, t, col, fs=7.5)
        arr(ax, 2.1, 1.75, 3.7, y)
        arr(ax, 6.0, y, 7.6, 1.75)
    box(ax, 7.6, 1.3, 2.1, 0.9, "combined\nresult", C["green"], fs=7.5)


# ------------------------------------------------------- Parts 8-9 tech and eval

@fig("Moore's law", "Starting from the Intel 4004's 2,300 transistors in 1971 and doubling every two years gives the straight line on this log scale.", h=2.2)
def _(ax):
    yrs = np.arange(1971, 2025)
    ax.semilogy(yrs, 2300 * 2 ** ((yrs - 1971) / 2), color=C["blue"], lw=2.5)
    ax.set_xlabel("year")
    ax.set_ylabel("transistors per chip (log)")


@fig("Continuous batching", "Static batching waits for the slowest request before starting new work (grey gaps are an idle GPU). Continuous batching refills each slot the moment it frees. Illustrative timeline.", h=2.3, cols=2)
def _(axs):
    reqs = [3, 8, 2, 5, 4, 3, 6, 2, 3, 4]
    for ax, title in [(axs[0], "static: whole batch waits"), (axs[1], "continuous: slots refill")]:
        ax.set_xlim(0, 19)
        ax.set_ylim(-0.5, 3.9)
        ax.set_yticks([])
        ax.set_xlabel("time")
        ax.set_title(title, fontweight="bold")
    cols = [C["blue"], C["teal"], C["amber"], C["purple"]]
    start = 0
    for b in range(0, len(reqs), 4):
        batch = reqs[b:b + 4]
        end = start + max(batch)
        for s, L in enumerate(batch):
            axs[0].barh(s, L, left=start, color=cols[s], alpha=1 if b == 0 else 0.6)
            axs[0].barh(s, end - start - L, left=start + L, color=C["soft"])
        start = end
    free = [0.0, 0.0, 0.0, 0.0]
    for k, L in enumerate(reqs):
        s = int(np.argmin(free))
        axs[1].barh(s, L, left=free[s], color=cols[s], alpha=1 if k < 4 else 0.6, edgecolor="white")
        free[s] += L
    axs[0].text(18.8, 3.55, f"all done at t = {start}", ha="right", fontsize=7.5)
    axs[1].text(18.8, 3.55, f"all done at t = {int(max(free))}", ha="right", fontsize=7.5)


@fig("Accuracy, precision, recall and F1", "1,000 screening cases. Accuracy looks great at 95%, but 30 of the 110 alarms are false (precision 0.73) and 20 real cases are missed (recall 0.80).", h=2.5)
def _(ax):
    M = np.array([[80, 20], [30, 870]])
    ax.imshow([[1, 0.3], [0.3, 1]], cmap="Blues", vmin=0, vmax=1.6)
    labels = [["true positive", "false negative"], ["false positive", "true negative"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]}\n{labels[i][j]}", ha="center", va="center", fontsize=8.5)
    ax.set_xticks([0, 1], ["predicted sick", "predicted healthy"])
    ax.set_yticks([0, 1], ["actually sick", "actually healthy"])


@fig("ROC curve and AUC", "Each curve traces true alarms against false alarms as the threshold moves. A useful model hugs the top-left; the diagonal is random guessing.", h=2.4)
def _(ax):
    f = np.linspace(0, 1, 200)
    ax.plot(f, f ** 0.18, color=C["green"], lw=2.5, label="strong model")
    ax.plot(f, f ** 0.5, color=C["amber"], lw=2.5, label="weaker model")
    ax.plot(f, f, color=C["grey"], ls="--", label="random")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="lower right")


@fig("Calibration", "When a model says 80%, is it right 80% of the time? A calibrated model follows the diagonal. An overconfident one is flatter: at 90% stated confidence it is right far less often. Illustrative.", h=2.4)
def _(ax):
    c = np.linspace(0.05, 0.95, 10)
    ax.plot([0, 1], [0, 1], color=C["grey"], ls="--", label="perfect")
    ax.plot(c, c - 0.02, "o-", color=C["green"], label="calibrated")
    ax.plot(c, 0.5 + (c - 0.5) * 0.55, "o-", color=C["coral"], label="overconfident")
    ax.set_xlabel("stated confidence")
    ax.set_ylabel("actual accuracy")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8)


def render():
    manifest = {}
    for name, caption, h, cols, fn in REG:
        figure, axes = plt.subplots(1, cols, figsize=(6.8, h))
        fn(axes)
        figure.tight_layout()
        path = f"{OUT}/{slug(name)}.png"
        figure.savefig(path, dpi=170, facecolor="white")
        plt.close(figure)
        manifest[name] = {"file": os.path.basename(path), "caption": caption}
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    print(f"Rendered {len(manifest)} diagrams")


if __name__ == "__main__":
    render()
