"""Figures and LaTeX tables of the paper, from the MLflow export in data/runs.json.

    python paper/make_figures.py

data/runs.json holds the latest run of every (dataset, model, configuration)
of the standard suite with per-epoch histories (exported from mlflow.db).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
RUNS = json.loads((HERE / "data" / "runs.json").read_text(encoding="utf-8"))
IDX = {(r["dataset"], r["model"], r["config"]): r for r in RUNS}

WORKLOADS = [
    ("mnist", "mlp", "MNIST MLP"),
    ("mnist", "cnn", "MNIST CNN"),
    ("mnist", "lstm", "MNIST LSTM"),
    ("mnist", "transformer", "MNIST ViT"),
    ("fashion_mnist", "cnn", "F-MNIST CNN"),
    ("fashion_mnist", "transformer_gelu", "F-MNIST ViT"),
    ("cifar10", "cnn", "C10 CNN"),
    ("cifar10", "transformer_gelu", "C10 ViT"),
    ("cifar10", "resnet18", "C10 ResNet-18"),
    ("cifar100", "resnet18", "C100 ResNet-18"),
]
CONFIGS = [
    "gpu", "cpu", "sim+gpu", "cpu+gpu", "npu+cpu", "npu+gpu",
    "npu+gpu-pipelined", "npu-all+cpu", "npu-all+gpu", "npu-all+gpu+eltwise",
]  # fmt: skip

plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})


def s_per_epoch(r):
    t = r["hist"]["epoch_train_time_s"]
    return sum(t) / len(t)


# -- Fig: training time per epoch relative to native GPU (heatmap) -----------------
mat = np.full((len(CONFIGS), len(WORKLOADS)), np.nan)
for i, c in enumerate(CONFIGS):
    for j, (d, m, _) in enumerate(WORKLOADS):
        r = IDX.get((d, m, c))
        if r:
            mat[i, j] = s_per_epoch(r) / s_per_epoch(IDX[(d, m, "gpu")])
fig, ax = plt.subplots(figsize=(7.0, 3.2))
im = ax.imshow(np.log2(mat), cmap="RdYlGn_r", vmin=-2, vmax=3.5, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if not np.isnan(mat[i, j]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
ax.set_xticks(range(len(WORKLOADS)), [w[2] for w in WORKLOADS], rotation=35, ha="right")
ax.set_yticks(range(len(CONFIGS)), CONFIGS)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("log$_2$ (time / native GPU)")
fig.tight_layout()
fig.savefig(FIG / "time_heatmap.pdf")
fig.savefig(FIG / "time_heatmap.png", dpi=200)
plt.close(fig)

# -- Fig: accuracy difference to native GPU (completed runs only) --------------------
fig, ax = plt.subplots(figsize=(7.0, 2.4))
acc_configs = ["cpu", "sim+gpu", "cpu+gpu", "npu+cpu", "npu+gpu", "npu+gpu-pipelined",
               "npu-all+cpu", "npu-all+gpu", "npu-all+gpu+eltwise"]  # fmt: skip
width = 0.8 / len(acc_configs)
cmap = plt.get_cmap("tab10")
for k, c in enumerate(acc_configs):
    xs, ys = [], []
    for j, (d, m, _) in enumerate(WORKLOADS[:8]):  # ResNet runs partly truncated: Fig. curves
        r = IDX.get((d, m, c))
        if r and len(r["hist"]["test_acc"]) == int(r["epochs"]):
            xs.append(j + (k - len(acc_configs) / 2) * width)
            ys.append(100 * (r["hist"]["test_acc"][-1] - IDX[(d, m, "gpu")]["hist"]["test_acc"][-1]))
    ax.bar(xs, ys, width=width, label=c, color=cmap(k))
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(range(8), [w[2] for w in WORKLOADS[:8]], rotation=20, ha="right")
ax.set_ylabel("$\\Delta$ test accuracy (points)")
ax.legend(ncol=5, fontsize=6, loc="lower left", frameon=False)
ax.set_ylim(-1.8, 0.6)
fig.tight_layout()
fig.savefig(FIG / "accuracy_delta.pdf")
fig.savefig(FIG / "accuracy_delta.png", dpi=200)
plt.close(fig)

# -- Fig: ResNet-18 test-accuracy curves ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharex=True)
for ax, d, title in zip(axes, ("cifar10", "cifar100"), ("CIFAR-10", "CIFAR-100"), strict=True):
    for c, style in (("gpu", "k-"), ("sim+gpu", "b--"), ("npu+gpu", "g-"),
                     ("npu+gpu-pipelined", "r-"), ("npu-all+gpu", "m:"), ("cpu", "c-.")):  # fmt: skip
        h = IDX[(d, "resnet18", c)]["hist"]["test_acc"]
        ax.plot(range(1, len(h) + 1), [100 * v for v in h], style, lw=1, label=c)
    ax.set_title(f"ResNet-18, {title}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "resnet_curves.pdf")
fig.savefig(FIG / "resnet_curves.png", dpi=200)
plt.close(fig)

# -- Fig: ResNet-18 forward-pass breakdown, before / after the convolution path ------
# Measured with paper/profile notes (inference, batch 128, CIFAR-10 shapes), in ms.
before = {"NPU compute": 255, "host writes (bf16, copies, padding)": 289,
          "buffer syncs, result reads / copies": 227, "im2col + layout + other ops": 261}  # fmt: skip
after = {"NPU wait (not hidden)": 56, "launch + sync": 25, "im2col (bf16)": 42,
         "GPU copies + other ops": 151}  # fmt: skip
fig, ax = plt.subplots(figsize=(7.0, 2.4))
handles = []
for y, (name, parts) in enumerate((("generic path", before), ("streamed zero-copy", after))):
    left = 0
    for k, (label, v) in enumerate(parts.items()):
        h = ax.barh(y, v, left=left, color=plt.get_cmap("tab20")(k + 4 * y), edgecolor="white")
        handles.append((h, f"{label} ({v} ms)"))
        left += v
    ax.text(left + 10, y, f"{left} ms", va="center", fontsize=7)
ax.axvline(103, color="black", ls="--", lw=0.8)
ax.text(108, 0.5, "native GPU (103 ms)", fontsize=6, va="center")
ax.set_yticks([0, 1], ["generic path", "streamed zero-copy"])
ax.set_xlabel("ResNet-18 forward pass, CIFAR-10, batch 128 (ms)")
ax.set_xlim(0, 1150)
ax.legend([h for h, _ in handles], [t for _, t in handles], fontsize=6, ncol=2,
          loc="upper center", bbox_to_anchor=(0.5, -0.55), frameon=False)
fig.tight_layout()
fig.savefig(FIG / "forward_breakdown.pdf")
fig.savefig(FIG / "forward_breakdown.png", dpi=200)
plt.close(fig)

# -- LaTeX tables ----------------------------------------------------------------------
def tex_table(fn, fmt):
    lines = []
    for c in CONFIGS:
        cells = []
        for d, m, _ in WORKLOADS:
            r = IDX.get((d, m, c))
            cells.append(fmt(r) if r else "--")
        lines.append(f"\\texttt{{{c}}} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def acc(r):
    h = r["hist"]["test_acc"]
    s = f"{100 * h[-1]:.2f}"
    return s if len(h) == int(r["epochs"]) else f"{s}$^{{{len(h)}}}$"


(FIG / "table_accuracy.tex").write_text(tex_table(None, acc), encoding="utf-8")
(FIG / "table_time.tex").write_text(
    tex_table(None, lambda r: f"{s_per_epoch(r):.1f}"), encoding="utf-8"
)
print("figures and tables written to", FIG)


# == conv-v2 campaign (streamed zero-copy convolution path) ===========================
V2 = json.loads((HERE / "data" / "runs_conv_v2.json").read_text(encoding="utf-8"))


def v2(suite, dataset, model, config):
    return next(r for r in V2 if (r["suite"], r["dataset"], r["model"], r["config"]) ==
                (suite, dataset, model, config))  # fmt: skip


def mean_epoch(r, key="epoch_train_time_s"):
    h = r["hist"][key]
    return sum(h) / len(h)


V2_CONFIGS = ["npu+gpu", "npu+gpu-pipelined", "npu-all+gpu", "npu+cpu", "npu-all+cpu"]

# -- Fig: ResNet-18 time per epoch, generic path vs streamed path -----------------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, d, title in zip(axes, ("cifar10", "cifar100"), ("CIFAR-10", "CIFAR-100"), strict=True):
    xs = np.arange(len(V2_CONFIGS))
    before = [s_per_epoch(IDX[(d, "resnet18", c)]) for c in V2_CONFIGS]
    after = [mean_epoch(v2("conv-v2", d, "resnet18", c)) for c in V2_CONFIGS]
    ax.bar(xs - 0.2, before, 0.4, label="generic path", color="#bbbbbb")
    ax.bar(xs + 0.2, after, 0.4, label="streamed zero-copy path", color="#2b7bba")
    ax.axhline(s_per_epoch(IDX[(d, "resnet18", "gpu")]), color="black", ls="--", lw=0.8)
    ax.axhline(s_per_epoch(IDX[(d, "resnet18", "cpu")]), color="black", ls=":", lw=0.8)
    ax.text(len(V2_CONFIGS) - 0.5, s_per_epoch(IDX[(d, "resnet18", "gpu")]) + 12,
            "native GPU", fontsize=6, ha="right")  # fmt: skip
    ax.text(len(V2_CONFIGS) - 0.5, s_per_epoch(IDX[(d, "resnet18", "cpu")]) + 12,
            "native CPU", fontsize=6, ha="right")  # fmt: skip
    ax.set_xticks(xs, V2_CONFIGS, rotation=25, ha="right")
    ax.set_title(f"ResNet-18, {title}")
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("training time per epoch (s)")
axes[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "resnet_before_after.pdf")
fig.savefig(FIG / "resnet_before_after.png", dpi=200)
plt.close(fig)

# -- Tables -----------------------------------------------------------------------------
rows = []
for c in ["gpu", "cpu", *V2_CONFIGS]:
    cells = [rf"\texttt{{{c}}}"]
    for d in ("cifar10", "cifar100"):
        old = s_per_epoch(IDX[(d, "resnet18", c)])
        try:
            new_run = v2("conv-v2", d, "resnet18", c)
        except StopIteration:
            new_run = None  # native baselines re-run on CIFAR-10 only
        new = mean_epoch(new_run) if new_run else None
        acc = 100 * (new_run or IDX[(d, "resnet18", c)])["hist"]["test_acc"][-1]
        cells += [f"{old:.0f}", "--" if new is None else f"{new:.0f}",
                  "--" if new is None else rf"{old / new:.2f}$\times$", f"{acc:.2f}"]  # fmt: skip
    rows.append(" & ".join(cells) + r" \\")
(FIG / "table_conv_v2.tex").write_text("\n".join(rows), encoding="utf-8")

seed_rows = []
for c in ("gpu", "npu+gpu"):
    runs = [v2(s, "cifar10", "resnet18", c) for s in ("conv-v2", "conv-v2-seed1", "conv-v2-seed2")]
    accs = np.array([100 * r["hist"]["test_acc"][-1] for r in runs])
    times = np.array([mean_epoch(r) for r in runs])
    seed_rows.append(
        rf"\texttt{{{c}}} & " + " & ".join(f"{a:.2f}" for a in accs)
        + rf" & {accs.mean():.2f} $\pm$ {accs.std(ddof=1):.2f}"
        + rf" & {times.mean():.0f} $\pm$ {times.std(ddof=1):.0f} \\"
    )
(FIG / "table_seeds.tex").write_text("\n".join(seed_rows), encoding="utf-8")

energy_rows = []
for c in ("gpu", "npu+gpu", "cpu", "npu+cpu"):
    h = v2("conv-v2-energy", "cifar10", "resnet18", c)["hist"]
    t, e, p = h["epoch_train_time_s"][-1], h["train_energy_j"][-1], h["train_power_mean_w"][-1]
    energy_rows.append(
        rf"\texttt{{{c}}} & {t / 100:.3f} & {p:.1f} & {e / 100:.1f} & "
        f"{h['epoch_test_time_s'][-1]:.1f} & {h['test_energy_j'][-1]:.0f} \\\\"
    )
(FIG / "table_energy.tex").write_text("\n".join(energy_rows), encoding="utf-8")

zc_rows = []
for c in ("npu+gpu", "npu+gpu-nozc"):
    r = v2("conv-v2-ablation", "cifar10", "resnet18", c)
    h, m = r["hist"], r["last"]
    zc_rows.append(
        rf"\texttt{{{c}}} & {h['epoch_train_time_s'][-1] / 100:.3f} & "
        f"{h['epoch_test_time_s'][-1]:.1f} & {m['train_npu_mean']:.0f} & "
        f"{m['train_gpu_mean']:.0f} & {m['train_cpu_mean']:.0f} & {h['train_loss'][-1]:.4f} \\\\"
    )
(FIG / "table_zero_copy.tex").write_text("\n".join(zc_rows), encoding="utf-8")
print("conv-v2 figures and tables written")
