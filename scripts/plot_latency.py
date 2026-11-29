"""Render the p90 comparison from rwbench compare --format json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    data = json.loads(args.measurements.read_text(encoding="utf-8"))
    runs = list(dict.fromkeys(round_["run"] for round_ in data["rounds"]))
    labels = [f"Run {runs.index(row['run']) + 1}, round {row['round']}" for row in data["rounds"]]
    labels.append("Pooled")
    rows = [*data["rounds"], data["overall"]]

    ink, muted, teal, navy = "#132e45", "#496179", "#00776f", "#254979"
    fig, ax = plt.subplots(figsize=(10, 4.65), facecolor="white")
    fig.subplots_adjust(left=0.21, right=0.93, bottom=0.19, top=0.71)
    pooled = data["overall"]["by_threads"]
    p90_one, p90_four = (pooled[threads]["p90_latency_s"] for threads in ("1", "4"))
    title = "Tail latency by CPU thread budget"
    if p90_one is not None and p90_four is not None and p90_four < p90_one:
        title = "Four threads shorten tail latency"
    fig.text(0.045, 0.92, title, fontsize=22, weight="bold", color=ink)
    fig.text(
        0.045, 0.855,
        f"{data['inputs']['machine']['cpu']}  ·  {data['distinct_clips']} Kinyarwanda clips  ·  "
        "One transcript at a time after model warm-up",
        fontsize=10.5, color=muted,
    )
    fig.text(0.05, 0.77, "●  4 intra-op threads", color=teal, weight="bold", fontsize=11)
    fig.text(0.285, 0.77, "◆  1 intra-op thread", color=navy, weight="bold", fontsize=11)

    values = []
    for y, row in enumerate(rows):
        one = row["by_threads"]["1"]["p90_latency_s"]
        four = row["by_threads"]["4"]["p90_latency_s"]
        if one is None or four is None:
            continue
        pooled = y == len(rows) - 1
        if pooled:
            ax.axhspan(y - 0.43, y + 0.43, color="#eaf5f3", zorder=0)
        ax.hlines(y, four, one, color="#90a5b8", linewidth=2.5, zorder=2)
        ax.scatter(four, y, s=70, color=teal, marker="o", zorder=3)
        ax.scatter(one, y, s=60, color=navy, marker="D", zorder=3)
        for value, color, offset, align in ((four, teal, -10, "right"), (one, navy, 10, "left")):
            ax.annotate(
                f"{value:.3f}", (value, y), xytext=(offset, 0), textcoords="offset points",
                ha=align, va="center", color=color, fontsize=10, weight="bold" if pooled else "normal",
            )
        values.extend((one, four))
    if not values:
        parser.error("measurements contain no matched p90 values")
    margin = max(0.15, (max(values) - min(values)) * 0.28)
    ax.set_xlim(max(0, min(values) - margin), max(values) + margin)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel("90th-percentile clip latency (seconds)  ·  lower is faster", color=ink, labelpad=9)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10, colors=muted)
    ax.grid(axis="x", color="#dbe4ec", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.045, 0.035,
        f"Pooled from {data['overall']['matched']} matched observations per setting across {len(rows) - 1} rounds.",
        fontsize=9, color=muted,
    )
    args.image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.image, dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()
