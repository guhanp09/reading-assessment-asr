"""Render language and noise slices from a reading-reliability report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.source.read_text(encoding="utf-8"))
    labels = {"en": "English", "hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "te": "Telugu"}
    measurements = {(row["slice"]["language"], row["slice"]["noise"]): row["metrics"]["wcpm"]
                    for row in report["slices"] if set(row["slice"]) == {"language", "noise"}}

    figure, axis = plt.subplots(figsize=(8, 3.5), dpi=150)
    figure.patch.set_facecolor("#F5F8F8")
    axis.set_facecolor("#F5F8F8")
    for noise, color, marker, offset in [("quiet", "#00645B", "o", -0.14), ("classroom", "#B6442D", "s", 0.14)]:
        for index, language in enumerate(labels):
            point = measurements[(language, noise)]
            value = point["mae"]
            lower, upper = point["mae_interval_95"]
            axis.errorbar(value, index + offset, xerr=[[max(0, value - lower)], [max(0, upper - value)]],
                          fmt=marker, color=color, linewidth=1.5, capsize=3, markersize=6,
                          label=noise.title() if index == 0 else None)
    axis.set_yticks(range(len(labels)), labels.values())
    axis.invert_yaxis()
    axis.set_xlim(-0.2, 8.0)
    axis.set_xlabel("Mean absolute WCPM error · 95% speaker-bootstrap interval", color="#374B52")
    axis.grid(axis="x", color="#DBE3E5", linewidth=0.75)
    axis.set_axisbelow(True)
    limit = report["policy"]["max_wcpm_mae_upper"]
    axis.axvline(limit, color="#56686A", linestyle="--", linewidth=1)
    axis.text(limit + 0.1, 0.2, "Review threshold", fontsize=8, color="#455D62")
    axis.tick_params(length=0, labelcolor="#243940")
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(loc="lower right", frameon=False)
    figure.text(0.12, 0.94, "Reading-score error by language and noise", fontsize=16, weight="bold", color="#153037")
    figure.text(0.12, 0.875, "500 simulated clips · 125 speakers · 25 speakers per language", fontsize=9, color="#425860")
    figure.subplots_adjust(left=0.14, right=0.96, top=0.81, bottom=0.15)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, facecolor=figure.get_facecolor())


if __name__ == "__main__":
    main()
