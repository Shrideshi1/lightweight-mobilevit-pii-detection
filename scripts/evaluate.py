"""Reproduce final PII detection accuracy.

Evaluates the packaged MobileViT and OCR configurations
against the synthetic held-out test datasets.

Historical results are never overwritten.
"""

import argparse
import csv
import json
import platform
import time

from datetime import datetime, timezone
from pathlib import Path

from common import (
    ROOT,
    GENERATED_DIR,
    DATASET_ROOTS,
    PII_CLASSES,
    PRIMARY_THRESHOLD,
    PRIVACY_THRESHOLD,
    MATCHING_IOU_THRESHOLD,
    NMS_IOU_THRESHOLD,
    EXPECTED_MODEL_SHA256,
    load_dataset_records,
    evaluate_document,
    aggregate_metrics,
    aggregate_per_class,
    calculate_metrics,
    verify_model
)


CONFIGURATIONS = (
    "MobileViT Primary",
    "MobileViT Privacy",
    "OCR Original",
    "OCR Optimized"
)


# Previously recorded final test detection counts.
# These are reference values, not generated predictions.

HISTORICAL_COUNTS = {
    "MobileViT Primary": (1302, 360, 153),
    "MobileViT Privacy": (1344, 529, 111),
    "OCR Original": (1069, 473, 386),
    "OCR Optimized": (1256, 384, 199)
}


def write_csv(path, rows):
    """Write non-empty tabular results."""

    if not rows:

        raise ValueError(
            f"No rows available for {path.name}"
        )

    with path.open(
        "x",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json(path, content):
    """Write JSON without overwriting existing results."""

    with path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=2,
            allow_nan=False
        )


def create_output_directory():
    """Create an independent directory for each execution."""

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    output_dir = (
        GENERATED_DIR
        / "accuracy"
        / timestamp
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    return output_dir


def build_summary_rows(document_results):
    """Create dataset-level and combined micro metrics."""

    summary_rows = []
    class_rows = []

    dataset_names = [
        *DATASET_ROOTS,
        "Combined"
    ]

    for configuration in CONFIGURATIONS:

        for dataset in dataset_names:

            selected = [
                row for row in document_results
                if row["configuration"] == configuration
                and (
                    dataset == "Combined"
                    or row["dataset"] == dataset
                )
            ]

            if not selected:

                continue

            metrics = aggregate_metrics(selected)

            matched_ious = [
                match["iou"]
                for row in selected
                for match in row["matches"]
            ]

            summary_rows.append({
                "configuration": configuration,
                "dataset": dataset,
                "documents": len(selected),
                "ground_truth_regions": sum(
                    row["ground_truth_count"]
                    for row in selected
                ),
                "predictions": sum(
                    row["prediction_count"]
                    for row in selected
                ),
                **metrics,
                "zero_prediction_documents": sum(
                    row["prediction_count"] == 0
                    for row in selected
                ),
                "mean_matched_iou": (
                    sum(matched_ious) / len(matched_ious)
                    if matched_ious else 0.0
                )
            })

            per_class = aggregate_per_class(
                selected
            )

            for category in PII_CLASSES:

                class_rows.append({
                    "configuration": configuration,
                    "dataset": dataset,
                    "category": category,
                    **per_class[category]
                })

    return summary_rows, class_rows


def compare_historical_results(summary_rows):
    """Compare generated counts with recorded test counts."""

    comparison_rows = []

    for configuration in CONFIGURATIONS:

        actual = next(
            row for row in summary_rows
            if row["configuration"] == configuration
            and row["dataset"] == "Combined"
        )

        expected_tp, expected_fp, expected_fn = (
            HISTORICAL_COUNTS[configuration]
        )

        expected_metrics = calculate_metrics(
            expected_tp,
            expected_fp,
            expected_fn
        )

        counts_match = (
            actual["tp"] == expected_tp
            and actual["fp"] == expected_fp
            and actual["fn"] == expected_fn
        )

        comparison_rows.append({
            "configuration": configuration,

            "historical_tp": expected_tp,
            "reproduced_tp": actual["tp"],
            "tp_difference":
                actual["tp"] - expected_tp,

            "historical_fp": expected_fp,
            "reproduced_fp": actual["fp"],
            "fp_difference":
                actual["fp"] - expected_fp,

            "historical_fn": expected_fn,
            "reproduced_fn": actual["fn"],
            "fn_difference":
                actual["fn"] - expected_fn,

            "historical_precision":
                expected_metrics["precision"],

            "reproduced_precision":
                actual["precision"],

            "historical_recall":
                expected_metrics["recall"],

            "reproduced_recall":
                actual["recall"],

            "historical_f1":
                expected_metrics["f1"],

            "reproduced_f1":
                actual["f1"],

            "f1_difference":
                actual["f1"] - expected_metrics["f1"],

            "historical_f2":
                expected_metrics["f2"],

            "reproduced_f2":
                actual["f2"],

            "exact_count_match":
                counts_match
        })

    return comparison_rows


def run_evaluation(limit_per_dataset=None):
    """Execute actual inference and evaluate predictions."""

    import torch
    import pytesseract
    import spacy

    from importlib import metadata

    from model_inference import (
        InferenceEngine,
        open_document
    )

    if (
        limit_per_dataset is not None
        and limit_per_dataset <= 0
    ):

        raise ValueError(
            "Document limit must be positive."
        )

    full_evaluation = limit_per_dataset is None

    verify_model()

    records = load_dataset_records(
        split="test"
    )

    if not full_evaluation:

        records = [
            record
            for dataset in DATASET_ROOTS
            for record in [
                item for item in records
                if item["dataset"] == dataset
            ][:limit_per_dataset]
        ]

    document_count = len(records)

    ground_truth_count = sum(
        len(record["annotations"])
        for record in records
    )

    expected_executions = (
        document_count * len(CONFIGURATIONS)
    )

    if full_evaluation:

        assert document_count == 195
        assert ground_truth_count == 1455
        assert expected_executions == 780

    print("Loading inference models...", flush=True)

    engine = InferenceEngine()
    engine.load_all()

    output_dir = create_output_directory()

    print(
        "Output directory:",
        output_dir.relative_to(ROOT),
        flush=True
    )

    print("Test documents:", document_count)
    print("Ground-truth regions:", ground_truth_count)
    print("Inference executions:", expected_executions)
    print("Full evaluation:", full_evaluation)

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    start_time = time.perf_counter()

    document_results = []
    prediction_records = []

    for index, record in enumerate(
        records,
        start=1
    ):

        image = open_document(
            record["image_path"]
        )

        if image.size != (
            record["width"],
            record["height"]
        ):

            raise ValueError(
                f"Image size mismatch: "
                f"{record['image_id']}"
            )

        for configuration in CONFIGURATIONS:

            predictions = engine.predict(
                image,
                configuration
            )

            evaluation = evaluate_document(
                predictions,
                record["annotations"]
            )

            assert (
                evaluation["tp"] + evaluation["fn"]
                == len(record["annotations"])
            )

            assert (
                evaluation["tp"] + evaluation["fp"]
                == len(predictions)
            )

            document_results.append({
                "configuration": configuration,
                "dataset": record["dataset"],
                "image_id": record["image_id"],
                **evaluation
            })

            prediction_records.append({
                "configuration": configuration,
                "dataset": record["dataset"],
                "image_id": record["image_id"],

                "image_path":
                    record["image_path"]
                    .relative_to(ROOT)
                    .as_posix(),

                "annotation_path":
                    record["annotation_path"]
                    .relative_to(ROOT)
                    .as_posix(),

                "predictions": predictions
            })

        if (
            index % 10 == 0
            or index == document_count
        ):

            elapsed = (
                time.perf_counter() - start_time
            )

            print(
                f"Processed {index}/{document_count} "
                f"documents | "
                f"{elapsed:.1f} seconds",
                flush=True
            )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    assert len(document_results) == (
        expected_executions
    )

    summary_rows, class_rows = (
        build_summary_rows(document_results)
    )

    assert len(summary_rows) == 16
    assert len(class_rows) == 112

    # Flatten document metrics for CSV output.

    document_csv_rows = [
        {
            key: value
            for key, value in row.items()
            if key not in {
                "matches",
                "per_class"
            }
        }
        for row in document_results
    ]

    write_csv(
        output_dir / "accuracy_per_document.csv",
        document_csv_rows
    )

    write_csv(
        output_dir / "accuracy_per_class.csv",
        class_rows
    )

    write_csv(
        output_dir / "accuracy_summary.csv",
        summary_rows
    )

    write_json(
        output_dir / "accuracy_predictions.json",
        prediction_records
    )

    # Only compare full-dataset runs with historical
    # full-dataset measurements.

    comparison_rows = []

    if full_evaluation:

        comparison_rows = compare_historical_results(
            summary_rows
        )

        write_csv(
            output_dir / "accuracy_reproduction.csv",
            comparison_rows
        )

    exact_reproduction = (
        all(
            row["exact_count_match"]
            for row in comparison_rows
        )
        if full_evaluation
        else None
    )

    report = {
        "started_at_utc": started_at,

        "completed_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "full_evaluation": full_evaluation,

        "limit_per_dataset": limit_per_dataset,

        "dataset_split": "test",

        "documents": document_count,

        "ground_truth_regions": ground_truth_count,

        "inference_executions":
            len(document_results),

        "configurations":
            list(CONFIGURATIONS),

        "model_sha256":
            EXPECTED_MODEL_SHA256,

        "primary_threshold":
            PRIMARY_THRESHOLD,

        "privacy_threshold":
            PRIVACY_THRESHOLD,

        "matching_iou_threshold":
            MATCHING_IOU_THRESHOLD,

        "nms_iou_threshold":
            NMS_IOU_THRESHOLD,

        "matching_method":
            "Class-aware greedy one-to-one matching "
            "ordered by descending IoU",

        "execution_device": "CPU",

        "torch_threads":
            torch.get_num_threads(),

        "torch_interop_threads":
            torch.get_num_interop_threads(),

        "environment": {
            "python":
                platform.python_version(),

            "torch":
                str(torch.__version__),

            "transformers":
                metadata.version("transformers"),

            "pytesseract":
                metadata.version("pytesseract"),

            "tesseract":
                str(
                    pytesseract.get_tesseract_version()
                ),

            "spacy":
                spacy.__version__,

            "spacy_english_model":
                metadata.version("en-core-web-sm")
        },

        "evaluation_elapsed_seconds":
            elapsed_seconds,

        "exact_historical_count_reproduction":
            exact_reproduction,

        "historical_comparison":
            comparison_rows,

        "historical_results_overwritten":
            False,

        "training_performed":
            False,

        "threshold_tuning_performed":
            False
    }

    write_json(
        output_dir / "evaluation_report.json",
        report
    )

    print("\nCOMBINED ACCURACY RESULTS")
    print("=" * 90)

    print(
        f"{'Configuration':<22} "
        f"{'TP':>5} {'FP':>5} {'FN':>5} "
        f"{'Precision':>10} {'Recall':>10} "
        f"{'F1':>8} {'F2':>8}"
    )

    for row in summary_rows:

        if row["dataset"] != "Combined":

            continue

        print(
            f"{row['configuration']:<22} "
            f"{row['tp']:>5} "
            f"{row['fp']:>5} "
            f"{row['fn']:>5} "
            f"{row['precision']:>10.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['f1']:>8.4f} "
            f"{row['f2']:>8.4f}"
        )

    if full_evaluation:

        print("\nHISTORICAL REPRODUCTION CHECK")
        print("=" * 70)

        for row in comparison_rows:

            status = (
                "EXACT MATCH"
                if row["exact_count_match"]
                else "DIFFERENCE DETECTED"
            )

            print(
                f"{row['configuration']:<22}: "
                f"{status}"
            )

    print(
        "\nTotal evaluation time:",
        f"{elapsed_seconds / 60:.2f} minutes"
    )

    print(
        "Results saved:",
        output_dir.relative_to(ROOT)
    )

    print(
        "Exact historical count reproduction:",
        exact_reproduction
    )

    return report


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Reproduce final document PII "
            "detection accuracy."
        )
    )

    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help=(
            "Optional smoke-test document limit "
            "for each dataset. Default: full test set."
        )
    )

    args = parser.parse_args()

    report = run_evaluation(
        limit_per_dataset=args.limit_per_dataset
    )

    if (
        report["full_evaluation"]
        and not report[
            "exact_historical_count_reproduction"
        ]
    ):

        print(
            "Evaluation completed, but historical "
            "counts were not reproduced exactly."
        )

        return 2

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
