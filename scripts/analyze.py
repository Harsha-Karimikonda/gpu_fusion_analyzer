"""Validate a completed sweep, fit the latency model, and generate figures."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.optimize import nnls

SIZES = tuple(2**power for power in range(12, 25))
COUNTS = (2, 4, 8, 16, 32)
STRATEGIES = ("separate", "packed", "contiguous")
HOLDOUT = {size * 1024 for size in (8, 64, 512, 4096)}
LABELS = {"separate": "Separate", "packed": "Packed fusion", "contiguous": "Contiguous"}
COLORS = {"separate": "#465675", "packed": "#007e81", "contiguous": "#bd5a24"}


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory, metadata):
    if metadata["correctness"] != "passed" or metadata["smoke"]:
        raise ValueError("Analysis requires a correctness-checked full sweep")
    groups = defaultdict(dict)
    with (directory / "raw.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            size = int(row["tensor_bytes"])
            count = int(row["tensor_count"])
            if row["mode"] != metadata["mode"] or int(row["logical_bytes"]) != size * count:
                raise ValueError("Inconsistent mode or payload in raw CSV")
            key = (size, count, row["strategy"], row["pass"])
            index = int(row["sample"])
            if index in groups[key]:
                raise ValueError(f"Duplicate sample {index} for {key}")
            groups[key][index] = row

    expected = {
        (size, count, strategy, measurement)
        for size in SIZES for count in COUNTS for strategy in STRATEGIES
        for measurement in ("end_to_end", "phase")
    }
    if groups.keys() != expected:
        raise ValueError(f"Missing groups: {sorted(expected - groups.keys())}; unexpected: {sorted(groups.keys() - expected)}")

    def values(key, fields, length):
        observations = groups[key]
        if observations.keys() != set(range(length)):
            raise ValueError(f"Unexpected sample coverage for {key}")
        result = np.array([[float(row[field]) for field in fields] for row in observations.values()])
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError(f"Invalid timing for {key}")
        return result

    summaries = {}
    for size in SIZES:
        for count in COUNTS:
            for strategy in STRATEGIES:
                key = (size, count, strategy)
                latencies = values((*key, "end_to_end"), ["latency_us"], metadata["samples"])
                p50, p95 = np.percentile(latencies, [50, 95])
                if p50 <= 0:
                    raise ValueError(f"Nonpositive median latency for {key}")
                phases = values((*key, "phase"), ["pack_us", "communication_us", "unpack_us"],
                                metadata["phase_samples"])
                pack, communication, unpack = np.median(phases, axis=0)
                summaries[key] = {
                    "mode": metadata["mode"], "tensor_bytes": size, "tensor_count": count,
                    "logical_bytes": size * count, "strategy": strategy,
                    "split": "holdout" if size in HOLDOUT else "train",
                    "p50_us": p50, "p95_us": p95, "effective_gb_s": size * count / (p50 * 1000),
                    "pack_p50_us": pack, "communication_p50_us": communication, "unpack_p50_us": unpack,
                }
    return summaries


def fit(summaries):
    train = [row for row in summaries.values() if row["split"] == "train"]

    def copy_features(row):
        return [1, row["tensor_count"], row["logical_bytes"] / 2**20]

    comm = [row for row in train if row["strategy"] in ("separate", "contiguous")]
    comm_features = [
        [row["tensor_count"] if row["strategy"] == "separate" else 1, row["logical_bytes"] / 2**20]
        for row in comm
    ]
    alpha, byte_term = nnls(comm_features, [row["p50_us"] for row in comm])[0]
    packed = [row for row in train if row["strategy"] == "packed"]
    features = [copy_features(row) for row in packed]
    pack = nnls(features, [row["pack_p50_us"] for row in packed])[0]
    unpack = nnls(features, [row["unpack_p50_us"] for row in packed])[0]

    predictions = []
    for size in sorted(HOLDOUT):
        for count in COUNTS:
            separate = summaries[size, count, "separate"]
            fused = summaries[size, count, "packed"]
            base = byte_term * size * count / 2**20
            separate_pred = count * alpha + base
            fused_pred = alpha + base + np.dot(copy_features(fused), pack + unpack)
            predicted = "packed" if fused_pred < separate_pred else "separate"
            measured = "packed" if fused["p50_us"] < separate["p50_us"] else "separate"
            fastest = min(separate["p50_us"], fused["p50_us"])
            chosen = summaries[size, count, predicted]["p50_us"]
            predictions.append({
                "tensor_bytes": size, "tensor_count": count, "predicted_winner": predicted,
                "measured_winner": measured, "predicted_separate_us": separate_pred,
                "predicted_packed_us": fused_pred, "measured_separate_us": separate["p50_us"],
                "measured_packed_us": fused["p50_us"], "penalty_us": chosen - fastest,
                "penalty_percent": 100 * (chosen - fastest) / fastest,
            })

    return predictions, {
        "training_sizes_bytes": sorted(set(SIZES) - HOLDOUT),
        "holdout_sizes_bytes": sorted(HOLDOUT),
        "alpha_us": alpha, "bandwidth_gb_s": (2**20 / (1000 * byte_term)) if byte_term else None,
        "communication_us_per_mib": byte_term,
        "copy_coefficient_order": ["intercept_us", "us_per_tensor", "us_per_mib"],
        "pack_coefficients": pack.tolist(), "unpack_coefficients": unpack.tolist(),
        "held_out_count": len(predictions),
        "winner_accuracy": sum(row["predicted_winner"] == row["measured_winner"] for row in predictions) / len(predictions),
        "mean_penalty_us": float(np.mean([row["penalty_us"] for row in predictions])),
        "max_penalty_us": max(row["penalty_us"] for row in predictions),
        "mean_penalty_percent": float(np.mean([row["penalty_percent"] for row in predictions])),
    }


def ratios_and_crossings(summaries):
    ratios = np.array([
        [summaries[size, count, "separate"]["p50_us"] / summaries[size, count, "packed"]["p50_us"]
         for size in SIZES]
        for count in COUNTS
    ])
    crossings = {}
    for count, values in zip(COUNTS, ratios):
        crossings[count] = [
            [left, right]
            for left, right, before, after in zip(SIZES, SIZES[1:], values, values[1:])
            if (before > 1) != (after > 1)
        ]
    return ratios, crossings


def size_label(size):
    return f"{size // 2**20}M" if size >= 2**20 else f"{size // 1024}K"


def plot(directory, summaries, ratios, title):
    fig, panels = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, count in zip(panels.flat, COUNTS):
        for strategy in STRATEGIES:
            rows = [summaries[size, count, strategy] for size in SIZES]
            axis.plot(SIZES, [row["p50_us"] for row in rows], color=COLORS[strategy],
                      marker="o", markersize=3, label=LABELS[strategy])
            axis.scatter(SIZES, [row["p95_us"] for row in rows], color=COLORS[strategy],
                         marker="+", s=20)
        axis.set(xscale="log", yscale="log", title=f"{count} tensors",
                 xticks=SIZES[::3], xticklabels=[size_label(size) for size in SIZES[::3]])
        axis.grid(alpha=0.2)
    guide = panels.flat[-1]
    guide.axis("off")
    handles, labels = panels.flat[0].get_legend_handles_labels()
    guide.legend(handles, labels, loc="upper left", frameon=False, title="Lines show p50 · + shows p95")
    example = {key: summaries[64 * 1024, 8, key] for key in STRATEGIES}
    guide.text(0.02, 0.13, "\n".join([
        "8 × 64 KiB",
        *(f"{LABELS[key]} p50  {example[key]['p50_us']:.1f} µs" for key in STRATEGIES),
        f"Separate / packed  {ratios[2, 4]:.2f}×",
        f"Pack / unpack  {example['packed']['pack_p50_us']:.1f} / "
        f"{example['packed']['unpack_p50_us']:.1f} µs",
    ]), transform=guide.transAxes, va="bottom")
    fig.suptitle(f"{title} · End-to-end latency")
    fig.supxlabel("Bytes per tensor (K = KiB, M = MiB)")
    fig.supylabel("Latency (µs)")
    fig.savefig(directory / "latency.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(13, 4.2), layout="constrained")
    log_span = max(1, int(np.ceil(np.abs(np.log2(ratios)).max())))
    mapped = axis.imshow(ratios, aspect="auto", cmap="RdBu",
                         norm=LogNorm(vmin=2.0**-log_span, vmax=2.0**log_span))
    axis.set(yticks=range(len(COUNTS)), yticklabels=COUNTS, ylabel="Tensor count",
             xticks=range(len(SIZES)), xticklabels=[size_label(size) for size in SIZES],
             xlabel="Bytes per tensor (K = KiB, M = MiB)",
             title=f"{title} · Packed fusion break-even (1.00×)")
    for (row, col), value in np.ndenumerate(ratios):
        axis.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if abs(np.log2(value)) > 0.65 * log_span else "#172332")
    ticks = [2.0**power for power in range(-log_span, log_span + 1)]
    bar = fig.colorbar(mapped, ax=axis, ticks=ticks, label="Separate p50 ÷ packed p50")
    bar.set_ticklabels([f"{value:g}×" for value in ticks])
    fig.savefig(directory / "break_even.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Evidence directory containing raw.csv and metadata.json")
    args = parser.parse_args()
    metadata = json.loads((args.results / "metadata.json").read_text())
    summaries = summarize(args.results, metadata)
    predictions, model = fit(summaries)
    ratios, crossings = ratios_and_crossings(summaries)
    model["crossing_brackets_bytes"] = crossings
    model["packed_wins"] = int((ratios > 1).sum())
    model["separate_wins"] = int((ratios < 1).sum())
    model["exact_ties"] = int((ratios == 1).sum())
    write_csv(args.results / "summary.csv", list(summaries.values()))
    write_csv(args.results / "predictions.csv", predictions)
    (args.results / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    title = "Two-GPU NCCL AllReduce" if metadata["mode"] == "nccl" else "Single-GPU CUDA host-to-device transfers"
    plot(args.results, summaries, ratios, title)
    print(f"{title}: {model['packed_wins']} / 65 configurations favor packed fusion.")
    print(f"Held-out winner accuracy: {model['winner_accuracy']:.0%}.")


if __name__ == "__main__":
    main()
