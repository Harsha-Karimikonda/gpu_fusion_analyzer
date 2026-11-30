"""Render the portfolio overview from two completed NCCL sweeps."""
import argparse
import json
from pathlib import Path

from analyze import COUNTS, SIZES, STRATEGIES, ratios_and_crossings, size_label, summarize
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

INK = "#152a3a"
MUTED = "#4f6572"
PAPER = "#f8faf9"
TEAL = "#097466"
AMBER = "#eed48a"
SLATE = "#e1eaef"


def load_sweep(path):
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["mode"] != "nccl":
        raise ValueError(f"Expected an NCCL sweep at {path}")
    return summarize(path, metadata), tuple(metadata["gpu_names"])


def render(first, repeat, gpu_names, output):
    first_ratios, _ = ratios_and_crossings(first)
    repeat_ratios, _ = ratios_and_crossings(repeat)
    # Exact ties share the mixed category because there is no strict winner.
    winners = np.ones(first_ratios.shape, dtype=int)
    winners[(first_ratios < 1) & (repeat_ratios < 1)] = 0
    winners[(first_ratios > 1) & (repeat_ratios > 1)] = 2

    fig = plt.figure(figsize=(12, 5.2), facecolor=PAPER)
    fig.text(0.06, 0.91, "When does AllReduce fusion pay off?", fontsize=26,
             fontweight="bold", color=INK)
    hardware = gpu_names[0].removeprefix("NVIDIA ")
    fig.text(0.06, 0.843, f"Two {hardware} GPUs  •  {winners.size} configurations per sweep  •  Two sweeps",
             fontsize=12, color=MUTED)
    grid = fig.add_gridspec(1, 2, left=0.07, right=0.95, bottom=0.22,
                            top=0.72, width_ratios=(1.65, 1), wspace=0.34)

    matrix = fig.add_subplot(grid[0])
    matrix.imshow(winners, aspect="auto", cmap=ListedColormap([SLATE, AMBER, TEAL]),
                  vmin=0, vmax=2, interpolation="none")
    matrix.set_title("Packed vs. separate across two runs", loc="left", pad=12,
                     fontweight="bold", color=INK)
    matrix.set(yticks=range(len(COUNTS)), yticklabels=COUNTS, ylabel="Tensor count",
               xticks=range(0, len(SIZES), 2), xticklabels=[size_label(size) for size in SIZES[::2]],
               xlabel="Payload per tensor (K = KiB, M = MiB)")
    matrix.set_xticks(np.arange(-0.5, len(SIZES)), minor=True)
    matrix.set_yticks(np.arange(-0.5, len(COUNTS)), minor=True)
    matrix.grid(which="minor", color=PAPER, linewidth=1)
    matrix.tick_params(which="both", length=0, pad=5, colors=INK)
    for spine in matrix.spines.values():
        spine.set_visible(False)
    matrix.legend(handles=[Patch(color=TEAL, label="Packed fusion"),
                           Patch(color=SLATE, label="Separate calls"),
                           Patch(color=AMBER, label="Mixed or tied")],
                  loc="upper left", bbox_to_anchor=(-0.02, -0.28), ncols=3,
                  frameon=False, fontsize=9, handlelength=1.1,
                  columnspacing=1.4, labelcolor=INK)

    bars = fig.add_subplot(grid[1], facecolor=PAPER)
    example = [repeat[64 * 1024, 8, strategy]["p50_us"] for strategy in STRATEGIES]
    bars.barh(range(len(example)), example, color=[SLATE, TEAL, "#344e68"],
              height=0.46, zorder=3)
    bars.set_title("Eight × 64 KiB tensors", loc="left", pad=12,
                   fontweight="bold", color=INK)
    bars.set(yticks=range(len(example)), yticklabels=["Separate", "Packed", "Contiguous"],
             xlabel="Median end-to-end latency (µs)", xlim=(0, max(example) * 1.22))
    bars.invert_yaxis()
    bars.tick_params(which="both", length=0, pad=5, colors=INK)
    bars.grid(axis="x", color="#d7e0e2", zorder=0)
    for spine in bars.spines.values():
        spine.set_visible(False)
    for index, value in enumerate(example):
        bars.annotate(f"{value:.1f}", xy=(value, index), xytext=(6, 0),
                      textcoords="offset points", va="center", color=INK, fontweight="bold")
    fig.text(0.65, 0.075, f"{example[0] / example[1]:.2f}× speedup from packing in the repeat run",
             fontsize=10, color=TEAL, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor=PAPER)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, first_gpus = load_sweep(args.first)
    repeat, repeat_gpus = load_sweep(args.repeat)
    if first_gpus != repeat_gpus or len(first_gpus) != 2 or first_gpus[0] != first_gpus[1]:
        parser.error("Both sweeps must use a pair of the same GPU model")
    render(first, repeat, first_gpus, args.output)


if __name__ == "__main__":
    main()
