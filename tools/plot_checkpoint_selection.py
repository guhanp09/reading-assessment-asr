"""Render the CTC learning curve used in the reviewer walkthrough."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVIDENCE = Path(__file__).resolve().parents[1] / "projects" / "hindi-asr" / "evidence"


def main():
    report = json.loads((EVIDENCE / "ctc.json").read_text(encoding="utf-8"))
    epochs = report["history"]
    x = [row["epoch"] for row in epochs]
    wer = [100 * row["validation"]["wer"] for row in epochs]
    loss = [row["training_ctc_loss"] for row in epochs[1:]]
    selected = report["selected_epoch"]
    before, after = (100 * report[key]["test"]["wer"] for key in ("baseline", "selected"))

    figure, (validation, training) = plt.subplots(1, 2, figsize=(8.5, 3.45), dpi=145)
    paper, teal, amber = "#f4f8f5", "#075b4c", "#ab482e"
    figure.patch.set_facecolor(paper)
    for axis in (validation, training):
        axis.set_facecolor(paper)
        axis.grid(axis="y", color="#d5e4da")
        axis.set_axisbelow(True)
        axis.set_xlabel("Epoch", color="#345148")
        axis.tick_params(length=0, labelcolor="#345148")
        for spine in axis.spines.values():
            spine.set_visible(False)
    validation.plot(x, wer, "o-", color=teal, linewidth=2, markersize=5)
    validation.scatter([selected], [wer[selected]], color=amber, zorder=3, s=52)
    validation.annotate("Selected by dev CER", (selected, wer[selected]), xytext=(1.5, 30),
                        color=amber, arrowprops={"arrowstyle": "->", "color": amber}, fontsize=8)
    validation.set_title("Development WER (%)", loc="left", fontsize=10, weight="bold")
    validation.set_xticks(x)
    training.plot(x[1:], loss, "s-", color=teal, linewidth=2, markersize=4)
    training.set_title("Training CTC loss", loc="left", fontsize=10, weight="bold")
    training.set_xticks(x[1:])

    figure.text(.075, .89, "Epoch 1 gave the lowest development CER", fontsize=16, weight="bold", color="#162a27")
    figure.text(.075, .825, f"Held-out WER {before:.2f}% → {after:.2f}% · 32 FLEURS Hindi test clips", fontsize=9, color="#345148")
    figure.subplots_adjust(left=.075, right=.96, top=.72, bottom=.17, wspace=.32)
    figure.savefig(EVIDENCE / "checkpoint-selection.png", facecolor=paper)


if __name__ == "__main__":
    main()
