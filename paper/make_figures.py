"""Figures and LaTeX tables of the paper, from the MLflow exports in data/.

    python paper/make_figures.py

Data
----
- data/runs.json: campaign A, the ``standard`` suite (generic convolution
  path): latest run of every (dataset, model, configuration), 108 runs.
- data/runs_conv_v2.json: campaign B, the follow-up campaign with the streamed
  zero-copy convolution path (suites conv-v2, conv-v2-seed1/2, conv-v2-ablation,
  conv-v2-energy, conv-v2-check), 30 runs.

The "final" results combine both: a campaign-B run (suite conv-v2, seed 0)
replaces the campaign-A run of the same (dataset, model, configuration); all
other campaign-A runs are unaffected by the convolution path.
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
A = json.loads((HERE / "data" / "runs.json").read_text(encoding="utf-8"))
B = json.loads((HERE / "data" / "runs_conv_v2.json").read_text(encoding="utf-8"))
IDX_A = {(r["dataset"], r["model"], r["config"]): r for r in A}
IDX_B = {(r["dataset"], r["model"], r["config"]): r for r in B if r["suite"] == "conv-v2"}
FINAL = {**IDX_A, **IDX_B}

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
NPU_CONFIGS = ["npu+gpu", "npu+gpu-pipelined", "npu-all+gpu", "npu+cpu", "npu-all+cpu"]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})


def write(name: str, text: str) -> None:
    (FIG / name).write_text(text, encoding="utf-8", newline="\n")


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def s_per_epoch(r, key="epoch_train_time_s"):
    h = r["hist"][key]
    return sum(h) / len(h)


def complete(r):
    return len(r["hist"]["test_acc"]) == int(r["epochs"])


def final_acc(r):
    return 100 * r["hist"]["test_acc"][-1]


def from_b(key):
    return key in IDX_B


# -- Heatmaps: time per epoch relative to native GPU --------------------------------------
def heatmap(index, name, caption_note=None):
    mat = np.full((len(CONFIGS), len(WORKLOADS)), np.nan)
    for i, c in enumerate(CONFIGS):
        for j, (d, m, _) in enumerate(WORKLOADS):
            r = index.get((d, m, c))
            if r:
                mat[i, j] = s_per_epoch(r) / s_per_epoch(index[(d, m, "gpu")])
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    im = ax.imshow(np.log2(mat), cmap="RdYlGn_r", vmin=-2, vmax=3.5, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                c, (d, m, _) = CONFIGS[i], WORKLOADS[j]
                mark = "*" if caption_note and from_b((d, m, c)) and c not in ("gpu", "cpu") else ""
                ax.text(j, i, f"{mat[i, j]:.2f}{mark}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(WORKLOADS)), [w[2] for w in WORKLOADS], rotation=35, ha="right")
    ax.set_yticks(range(len(CONFIGS)), CONFIGS)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("log$_2$ (time / native GPU)")
    fig.tight_layout()
    save(fig, name)


heatmap(FINAL, "time_heatmap", caption_note=True)
heatmap(IDX_A, "time_heatmap_generic")

# -- Accuracy difference to native GPU (final results, completed runs) --------------------
fig, ax = plt.subplots(figsize=(7.0, 2.5))
acc_configs = [c for c in CONFIGS if c != "gpu"]
width = 0.8 / len(acc_configs)
cmap = plt.get_cmap("tab10")
for k, c in enumerate(acc_configs):
    xs, ys = [], []
    for j, (d, m, _) in enumerate(WORKLOADS):
        r = FINAL.get((d, m, c))
        if r and complete(r):
            xs.append(j + (k - len(acc_configs) / 2 + 0.5) * width)
            ys.append(final_acc(r) - final_acc(FINAL[(d, m, "gpu")]))
    ax.bar(xs, ys, width=width, label=c, color=cmap(k))
ax.axhline(0, color="black", lw=0.5)
for y in (-0.3, 0.3):
    ax.axhline(y, color="gray", lw=0.4, ls=":")
ax.set_xticks(range(len(WORKLOADS)), [w[2] for w in WORKLOADS], rotation=25, ha="right")
ax.set_ylabel("$\\Delta$ test accuracy (points)")
ax.legend(ncol=5, fontsize=6, loc="lower left", frameon=False)
ax.set_ylim(-2.2, 0.8)
fig.tight_layout()
save(fig, "accuracy_delta")

# -- ResNet-18 test-accuracy curves (complete runs) ---------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharex=True)
styles = [("gpu", "k-"), ("cpu", "c-."), ("sim+gpu", "b--"), ("npu+gpu", "g-"),
          ("npu+cpu", "y-"), ("npu-all+gpu", "m:"), ("npu+gpu-pipelined", "r-")]  # fmt: skip
for ax, d, title in zip(axes, ("cifar10", "cifar100"), ("CIFAR-10", "CIFAR-100"), strict=True):
    for c, style in styles:
        h = FINAL[(d, "resnet18", c)]["hist"]["test_acc"]
        ax.plot(range(1, len(h) + 1), [100 * v for v in h], style, lw=1, label=c)
    ax.set_title(f"ResNet-18, {title}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=6, frameon=False, loc="lower right")
fig.tight_layout()
save(fig, "resnet_curves")

# -- ResNet-18 forward-pass breakdown (inference profile, ms) ------------------------------
before = {"NPU compute": 255, "host writes (bf16, copies, padding)": 289,
          "buffer syncs, result reads / copies": 227, "im2col + layout + other ops": 261}  # fmt: skip
after = {"NPU wait (not hidden)": 56, "launch + sync": 25, "im2col (bf16)": 42,
         "GPU copies + other ops": 151}  # fmt: skip
fig, ax = plt.subplots(figsize=(7.0, 2.4))
handles = []
for y, parts in enumerate((before, after)):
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
          loc="upper center", bbox_to_anchor=(0.5, -0.55), frameon=False)  # fmt: skip
fig.tight_layout()
save(fig, "forward_breakdown")

# -- ResNet-18 time per epoch, generic vs streamed path ----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, d, title in zip(axes, ("cifar10", "cifar100"), ("CIFAR-10", "CIFAR-100"), strict=True):
    xs = np.arange(len(NPU_CONFIGS))
    ax.bar(xs - 0.2, [s_per_epoch(IDX_A[(d, "resnet18", c)]) for c in NPU_CONFIGS], 0.4,
           label="generic path (campaign A)", color="#bbbbbb")  # fmt: skip
    ax.bar(xs + 0.2, [s_per_epoch(IDX_B[(d, "resnet18", c)]) for c in NPU_CONFIGS], 0.4,
           label="streamed zero-copy path (campaign B)", color="#2b7bba")  # fmt: skip
    for c, ls, label in (("gpu", "--", "native GPU"), ("cpu", ":", "native CPU")):
        y = s_per_epoch(FINAL[(d, "resnet18", c)])
        ax.axhline(y, color="black", ls=ls, lw=0.8)
        ax.text(len(NPU_CONFIGS) - 0.5, y + 12, label, fontsize=6, ha="right")
    ax.set_xticks(xs, NPU_CONFIGS, rotation=25, ha="right")
    ax.set_title(f"ResNet-18, {title}")
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("training time per epoch (s)")
axes[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "resnet_before_after")

# == LaTeX tables ==========================================================================
TT = "\\texttt"


def grid_table(index, fmt, mark_b=False):
    lines = []
    for c in CONFIGS:
        cells = []
        for d, m, _ in WORKLOADS:
            r = index.get((d, m, c))
            if not r:
                cells.append("--")
                continue
            cell = fmt(r)
            if mark_b and from_b((d, m, c)):
                cell += "$^{\\dagger}$"
            cells.append(cell)
        lines.append(f"{TT}{{{c}}} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def acc_cell(r):
    s = f"{final_acc(r):.2f}"
    return s if complete(r) else f"{s}$^{{{len(r['hist']['test_acc'])}}}$"


write("table_accuracy.tex", grid_table(FINAL, acc_cell, mark_b=True))
write("table_time.tex", grid_table(FINAL, lambda r: f"{s_per_epoch(r):.1f}", mark_b=True))
write("table_time_generic.tex", grid_table(IDX_A, lambda r: f"{s_per_epoch(r):.1f}"))

# ResNet-18 before / after, per configuration
rows = []
for c in ["gpu", "cpu", *NPU_CONFIGS]:
    cells = [f"{TT}{{{c}}}"]
    for d in ("cifar10", "cifar100"):
        old = s_per_epoch(IDX_A[(d, "resnet18", c)])
        new_run = IDX_B.get((d, "resnet18", c))
        if new_run is None:
            cells += [f"{old:.0f}", "--", "--", f"{final_acc(IDX_A[(d, 'resnet18', c)]):.2f}"]
        else:
            new = s_per_epoch(new_run)
            cells += [f"{old:.0f}", f"{new:.0f}", f"{old / new:.2f}$\\times$",
                      f"{final_acc(new_run):.2f}"]  # fmt: skip
    rows.append(" & ".join(cells) + " \\\\")
write("table_conv_v2.tex", "\n".join(rows))

# ResNet-18 per-phase times (ms per training step), CIFAR-10
phase_rows = []
for c in ["gpu", "cpu", "sim+gpu", *NPU_CONFIGS]:
    cells = [f"{TT}{{{c}}}"]
    for index in (IDX_A, IDX_B):
        r = index.get(("cifar10", "resnet18", c))
        if r is None:
            cells += ["--"] * 3
            continue
        m = r["last"]
        cells += [f"{m['phase_forward_ms']:.0f}", f"{m['phase_backward_ms']:.0f}",
                  f"{m.get('train_npu_mean', 0):.0f}"]  # fmt: skip
    phase_rows.append(" & ".join(cells) + " \\\\")
write("table_phases.tex", "\n".join(phase_rows))


def by_suite(suite, dataset, model, config):
    return next(r for r in B if (r["suite"], r["dataset"], r["model"], r["config"]) ==
                (suite, dataset, model, config))  # fmt: skip


seed_rows = []
for c in ("gpu", "npu+gpu"):
    runs = [by_suite(s, "cifar10", "resnet18", c) for s in ("conv-v2", "conv-v2-seed1", "conv-v2-seed2")]
    accs = np.array([final_acc(r) for r in runs])
    times = np.array([s_per_epoch(r) for r in runs])
    seed_rows.append(
        f"{TT}{{{c}}} & " + " & ".join(f"{a:.2f}" for a in accs)
        + f" & {accs.mean():.2f} $\\pm$ {accs.std(ddof=1):.2f}"
        + f" & {times.mean():.0f} $\\pm$ {times.std(ddof=1):.0f} \\\\"
    )
write("table_seeds.tex", "\n".join(seed_rows))

energy_rows = []
for c in ("gpu", "npu+gpu", "cpu", "npu+cpu"):
    h = by_suite("conv-v2-energy", "cifar10", "resnet18", c)["hist"]
    t, e, p = h["epoch_train_time_s"][-1], h["train_energy_j"][-1], h["train_power_mean_w"][-1]
    energy_rows.append(
        f"{TT}{{{c}}} & {t / 100:.3f} & {p:.1f} & {e / 100:.1f} & "
        f"{h['epoch_test_time_s'][-1]:.1f} & {h['test_energy_j'][-1]:.0f} \\\\"
    )
write("table_energy.tex", "\n".join(energy_rows))

zc_rows = []
for c in ("npu+gpu", "npu+gpu-nozc"):
    r = by_suite("conv-v2-ablation", "cifar10", "resnet18", c)
    h, m = r["hist"], r["last"]
    zc_rows.append(
        f"{TT}{{{c}}} & {h['epoch_train_time_s'][-1] / 100:.3f} & "
        f"{h['epoch_test_time_s'][-1]:.1f} & {m['train_npu_mean']:.0f} & "
        f"{m['train_gpu_mean']:.0f} & {m['train_cpu_mean']:.0f} & {h['train_loss'][-1]:.4f} \\\\"
    )
write("table_zero_copy.tex", "\n".join(zc_rows))

print("figures and tables written to", FIG)
