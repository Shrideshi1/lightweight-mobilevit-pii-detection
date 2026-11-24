"""Regenerate key tables and figures from saved measurements.

This script does not rerun model inference, CPU benchmarks,
statistical experiments or robustness experiments.
"""

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import os

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def find_result(filename):
    matches = list(
        (ROOT / "results").rglob(filename)
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {filename}, found {len(matches)}"
        )

    return matches[0]

def main():

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    output = (
        ROOT / "generated_results" / "figures" / timestamp
    )

    output.mkdir(parents=True, exist_ok=False)

    # Recorded experimental detection counts.
    # These counts were reproduced exactly by evaluate.py.

    accuracy = pd.DataFrame([
        ["MobileViT Primary", 1302, 360, 153],
        ["MobileViT Privacy", 1344, 529, 111],
        ["OCR Original", 1069, 473, 386],
        ["OCR Optimized", 1256, 384, 199]
    ], columns=["Configuration", "TP", "FP", "FN"])

    tp = accuracy["TP"]
    fp = accuracy["FP"]
    fn = accuracy["FN"]

    accuracy["Precision"] = tp / (tp + fp)
    accuracy["Recall"] = tp / (tp + fn)
    accuracy["F1"] = 2 * tp / (2 * tp + fp + fn)
    accuracy["F2"] = 5 * tp / (5 * tp + fp + 4 * fn)

    accuracy.to_csv(
        output / "accuracy_summary.csv",
        index=False
    )

    # Figure 1: Detection accuracy

    ax = accuracy.set_index("Configuration")[
        ["Precision", "Recall", "F1"]
    ].plot.bar(figsize=(10, 5))

    ax.set_ylabel("Score")
    ax.set_title("Combined Test Detection Accuracy")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(
        output / "detection_accuracy.png",
        dpi=200
    )
    plt.close()

    # Figure 2: Missed PII regions

    ax = accuracy.set_index("Configuration")[
        "FN"
    ].plot.bar(figsize=(9, 5))

    ax.set_ylabel("False negatives")
    ax.set_title("Missed PII Regions by Configuration")
    ax.tick_params(axis="x", rotation=15)
    ax.bar_label(ax.containers[0])

    plt.tight_layout()
    plt.savefig(
        output / "false_negatives.png",
        dpi=200
    )
    plt.close()

    # Export previously recorded experimental tables.

    tables = [
        "final_accuracy_all_datasets.csv",
        "cpu_latency_combined.csv",
        "robustness_combined.csv",
        "model_confidence_intervals.csv",
        "paired_bootstrap_comparison.csv",
        "final_comparative_summary.csv"
    ]

    for filename in tables:
        table = pd.read_csv(find_result(filename))
        table.to_csv(output / filename, index=False)

    print(accuracy.round(4).to_string(index=False))

    print("\nGenerated files:")

    for path in sorted(output.iterdir()):
        print(" -", path.name)

    print("\nSource: recorded experimental measurements")
    print("Model inference performed: NO")
    print("Benchmark or robustness rerun: NO")
    print("Output:", output.relative_to(ROOT))

if __name__ == "__main__":
    main()
