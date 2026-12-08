"""Plot the embedding benchmark: throughput, GPU memory and copy speed per batch size.

Reads reports/benchmark_embeddings.csv (written by bench_embeddings.py --save).
Four panels:
  CLIP and DINOv2 throughput: GPU forward alone (fp32, fp16) and the whole path
    (DataLoader -> pinned copy -> fp16 forward); CPU decode + preprocess was
    timed at batch 64 only, so it is drawn as a reference line
  GPU memory used by the process, as nvidia-smi reports it (CUDA context +
    what PyTorch reserved), against the GPU's total memory
  copy speed from RAM to the GPU, pageable vs pinned
"""

from itertools import pairwise

import matplotlib.pyplot as plt
import pandas as pd

from image_dataset_audit.dataset import REPORTS

CSV = REPORTS / "benchmark_embeddings.csv"
OUT = REPORTS / "benchmark_embeddings_plot.png"

# Limits of this machine (RTX 5070 Laptop), drawn as reference lines
GPU_MEMORY_MB = 8151 * 2**20 / 1e6  # nvidia-smi: 8151 MiB total
PCIE_MAX_GB_PER_S = 31.5  # PCIe gen 5 x8, from nvidia-smi's max link

MODELS = {"clip_b32": "CLIP ViT-B/32", "dinov2_b14": "DINOv2 ViT-B/14"}

# One color per precision across all panels; marker shape is a second cue.
FP16, FP32, FULL = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(
    ax, batches: list[int], ylabel: str, title: str, log: bool = True
) -> None:
    """Shared look: batch axis (log2 or linear), y from 0, recessive grid."""
    if log:
        ax.set_xscale("log", base=2)
        ax.set_xlim(batches[0] / 1.3, batches[-1] * 2.2)  # room for end labels
    else:
        ax.set_xlim(0, batches[-1] * 1.45)
    ax.set_xticks(batches, [str(b) for b in batches])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("batch size", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def line(
    ax,
    d: pd.DataFrame,
    y: str,
    label: str,
    fmt: str,
    label_y: float | None = None,
    **style,
) -> None:
    """One series with a direct label (name and last value) at its end.

    label_y places the label at another height (data units), for lines that
    end close together; by default it sits at the line's last point.
    """
    d = d.sort_values("batch")
    ax.plot(d["batch"], d[y], lw=2, ms=6, label=label, **style)
    last = d.iloc[-1]
    ax.annotate(
        f"{label}  {last[y]:{fmt}}",
        (last["batch"], last[y] if label_y is None else label_y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK,
    )


def spread(ends: list[float], gap: float) -> list[float]:
    """Label heights for line ends: same order, at least gap apart."""
    heights = list(ends)
    order = sorted(range(len(ends)), key=lambda i: ends[i])
    for prev, i in pairwise(order):
        heights[i] = max(heights[i], heights[prev] + gap)
    return heights


def reference(ax, y: float, text: str) -> None:
    """Horizontal reference line with its label above the left end."""
    ax.axhline(y, color=MUTED, lw=1, ls="--", zorder=0)
    ax.annotate(
        text,
        (0, y),
        xycoords=("axes fraction", "data"),
        xytext=(4, 3),
        textcoords="offset points",
        fontsize=8,
        color=MUTED,
    )


def main() -> None:
    df = pd.read_csv(CSV)
    df = df[df["images_per_s"].notna()]  # out-of-memory cases have no timing
    batches = sorted(df["batch"].unique())
    sample = int(df.loc[df["stage"] == "cpu", "images"].iloc[0])
    gpu_name = df["gpu"].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    # Throughput, one panel per model, same stages in each
    for ax, (model, name) in zip(axes[0], MODELS.items(), strict=True):
        m = df[df["model"] == model]
        gpu = m[m["stage"] == "gpu"]
        cpu = m.loc[m["stage"] == "cpu", "images_per_s"].iloc[0]
        top = max(m["images_per_s"].max(), cpu) * 1.15
        series = [
            (gpu[gpu["precision"] == "fp16"], "GPU fp16", FP16, "o"),
            (gpu[gpu["precision"] == "fp32"], "GPU fp32", FP32, "s"),
            (m[m["stage"] == "full"], "full path fp16", FULL, "^"),
        ]
        ends = [d.sort_values("batch")["images_per_s"].iloc[-1] for d, *_ in series]
        for (d, label, color, marker), label_y in zip(
            series, spread(ends, gap=0.06 * top), strict=True
        ):
            line(
                ax,
                d,
                "images_per_s",
                label,
                ",.0f",
                label_y=label_y,
                color=color,
                marker=marker,
            )
        reference(ax, cpu, f"CPU decode + preprocess, 14 workers: {cpu:,.0f}")
        style_axes(ax, batches, "images per second", f"{name}: throughput")
        ax.set_ylim(top=top)

    # Memory of the whole process (what decides whether a batch fits):
    # color = precision, marker and dash = model
    ax = axes[1, 0]
    gpu = df[df["stage"] == "gpu"]
    for model, name in MODELS.items():
        dash, marker = ("-", "o") if model == "clip_b32" else ("--", "s")
        for precision, color in (("fp32", FP32), ("fp16", FP16)):
            d = gpu[(gpu["model"] == model) & (gpu["precision"] == precision)]
            short = name.split()[0]
            line(
                ax,
                d,
                "process_mb",
                f"{short} {precision}",
                ",.0f",
                color=color,
                ls=dash,
                marker=marker,
            )
    reference(ax, GPU_MEMORY_MB, f"GPU memory: {GPU_MEMORY_MB:,.0f} MB")
    style_axes(
        ax,
        batches,
        "GPU memory used (MB)",
        "GPU memory used by the process (nvidia-smi, CUDA context included)",
        log=False,  # memory grows linearly with batch size: straight lines
    )
    ax.set_ylim(top=GPU_MEMORY_MB * 1.12)

    # Copy speed: neutral inks, since pinned/pageable are not precisions
    ax = axes[1, 1]
    copy = df[df["stage"] == "copy"]
    pinned = copy["pinned"].astype(bool)  # empty for other stages, set for copy
    line(ax, copy[pinned], "gb_per_s", "pinned", ".1f", color=INK, marker="o")
    line(
        ax,
        copy[~pinned],
        "gb_per_s",
        "pageable",
        ".1f",
        color=MUTED,
        ls="--",
        marker="s",
    )
    reference(ax, PCIE_MAX_GB_PER_S, f"PCIe link max: {PCIE_MAX_GB_PER_S} GB/s")
    style_axes(ax, batches, "GB/s", "Copy RAM -> GPU, one fp32 batch")
    ax.set_ylim(top=PCIE_MAX_GB_PER_S * 1.12)

    fig.suptitle(
        f"Embedding path on {gpu_name} ({sample:,} images, one run)",
        x=0.01,
        y=0.99,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=150)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
