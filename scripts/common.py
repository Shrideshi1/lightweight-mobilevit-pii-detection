"""Shared dataset and evaluation utilities.

All paths are resolved relative to the repository.
This module does not load models or perform training.
"""

from pathlib import Path
from collections import Counter
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parents[1]

APP_DIR = ROOT / "app"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
GENERATED_DIR = ROOT / "generated_results"

DATASET_ROOTS = {
    "Original": DATA_DIR / "synthetic_pii",
    "Diverse": DATA_DIR / "synthetic_pii_diverse",
    "Table": DATA_DIR / "synthetic_pii_table"
}

PII_CLASSES = (
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DOB",
    "ID_NUMBER",
    "ACCOUNT_NUMBER"
)

EXPECTED_TEST_DOCUMENTS = {
    "Original": 60,
    "Diverse": 75,
    "Table": 60
}

EXPECTED_TEST_REGIONS = {
    "Original": 341,
    "Diverse": 525,
    "Table": 589
}

PRIMARY_THRESHOLD = 0.80
PRIVACY_THRESHOLD = 0.75

MATCHING_IOU_THRESHOLD = 0.50
NMS_IOU_THRESHOLD = 0.50

EXPECTED_MODEL_SHA256 = (
    "02adbf42aa31f08bb6df1987cd05b30988"
    "abf982fd33062580ff3fde91d27ded"
)


def sha256_file(path):
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    """Read a UTF-8 JSON file."""

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def load_model_config():
    """Load the packaged final model configuration."""

    return load_json(
        APP_DIR / "model_config.json"
    )


def verify_model():
    """Verify the final selected checkpoint."""

    model_path = APP_DIR / "mobilevit_pii_final.pth"

    if sha256_file(model_path) != EXPECTED_MODEL_SHA256:

        raise ValueError(
            "Final model checksum mismatch."
        )

    return model_path


def load_dataset_records(
    dataset=None,
    split="test"
):
    """Load paired synthetic image and annotation records."""

    if split not in {
        "train", "validation", "test"
    }:

        raise ValueError(
            f"Unsupported dataset split: {split}"
        )

    if dataset is None:

        dataset_names = list(DATASET_ROOTS)

    elif dataset in DATASET_ROOTS:

        dataset_names = [dataset]

    else:

        raise ValueError(
            f"Unknown dataset: {dataset}"
        )

    records = []

    for dataset_name in dataset_names:

        dataset_root = DATASET_ROOTS[dataset_name]

        image_dir = (
            dataset_root / "images" / split
        )

        annotation_dir = (
            dataset_root / "annotations" / split
        )

        if not image_dir.is_dir():

            raise FileNotFoundError(image_dir)

        if not annotation_dir.is_dir():

            raise FileNotFoundError(annotation_dir)

        image_paths = {
            path.stem: path
            for path in image_dir.glob("*.png")
        }

        annotation_paths = {
            path.stem: path
            for path in annotation_dir.glob("*.json")
        }

        if image_paths.keys() != annotation_paths.keys():

            raise ValueError(
                f"Image/annotation mismatch: "
                f"{dataset_name}/{split}"
            )

        dataset_records = []

        for image_id in sorted(image_paths):

            annotation = load_json(
                annotation_paths[image_id]
            )

            if annotation["image_id"] != image_id:

                raise ValueError(
                    f"Image identifier mismatch: {image_id}"
                )

            if annotation["split"] != split:

                raise ValueError(
                    f"Split mismatch: {image_id}"
                )

            if annotation.get("synthetic") is not True:

                raise ValueError(
                    f"Non-synthetic record: {image_id}"
                )

            width = annotation["width"]
            height = annotation["height"]

            regions = annotation["annotations"]

            for region in regions:

                if region["category"] not in PII_CLASSES:

                    raise ValueError(
                        f"Unknown PII category: {image_id}"
                    )

                box = region["bbox"]

                if not valid_box(box):

                    raise ValueError(
                        f"Invalid annotation box: {image_id}"
                    )

                x1, y1, x2, y2 = box

                if not (
                    0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                ):

                    raise ValueError(
                        f"Out-of-bounds annotation: {image_id}"
                    )

            dataset_records.append({
                "dataset": dataset_name,
                "split": split,
                "image_id": image_id,
                "image_path": image_paths[image_id],
                "annotation_path":
                    annotation_paths[image_id],
                "width": width,
                "height": height,
                "annotations": regions
            })

        if split == "test":

            expected_documents = (
                EXPECTED_TEST_DOCUMENTS[dataset_name]
            )

            expected_regions = (
                EXPECTED_TEST_REGIONS[dataset_name]
            )

            if len(dataset_records) != expected_documents:

                raise ValueError(
                    f"Unexpected test document count: "
                    f"{dataset_name}"
                )

            region_count = sum(
                len(record["annotations"])
                for record in dataset_records
            )

            if region_count != expected_regions:

                raise ValueError(
                    f"Unexpected test annotation count: "
                    f"{dataset_name}"
                )

        records.extend(dataset_records)

    return records


def valid_box(box):
    """Check whether a bounding box is valid xyxy."""

    if len(box) != 4:

        return False

    if not all(
        math.isfinite(float(value))
        for value in box
    ):

        return False

    x1, y1, x2, y2 = map(float, box)

    return x2 > x1 and y2 > y1


def calculate_iou(box_a, box_b):
    """Calculate intersection over union for xyxy boxes."""

    if not valid_box(box_a) or not valid_box(box_b):

        return 0.0

    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    intersection_width = max(
        0.0,
        min(ax2, bx2) - max(ax1, bx1)
    )

    intersection_height = max(
        0.0,
        min(ay2, by2) - max(ay1, by1)
    )

    intersection = (
        intersection_width * intersection_height
    )

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def calculate_metrics(tp, fp, fn):
    """Calculate micro-averaged detection metrics."""

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn > 0 else 0.0
    )

    f2 = (
        5 * tp / (5 * tp + fp + 4 * fn)
        if 5 * tp + fp + 4 * fn > 0 else 0.0
    )

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2)
    }


def evaluate_document(
    predictions,
    ground_truth,
    iou_threshold=MATCHING_IOU_THRESHOLD
):
    """Perform class-aware greedy one-to-one matching.

    Candidate matches are ordered by descending IoU.
    Each prediction and ground-truth region may be
    matched at most once.
    """

    if not 0 < iou_threshold <= 1:

        raise ValueError("Invalid IoU threshold.")

    for prediction in predictions:

        if prediction["category"] not in PII_CLASSES:

            raise ValueError("Unknown prediction category.")

    candidates = []

    for pred_index, prediction in enumerate(predictions):

        for gt_index, target in enumerate(ground_truth):

            if prediction["category"] != target["category"]:

                continue

            iou = calculate_iou(
                prediction["bbox"],
                target["bbox"]
            )

            if iou >= iou_threshold:

                candidates.append(
                    (iou, pred_index, gt_index)
                )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    matched_predictions = set()
    matched_ground_truth = set()

    matches = []

    for iou, pred_index, gt_index in candidates:

        if pred_index in matched_predictions:

            continue

        if gt_index in matched_ground_truth:

            continue

        matched_predictions.add(pred_index)
        matched_ground_truth.add(gt_index)

        matches.append({
            "prediction_index": pred_index,
            "ground_truth_index": gt_index,
            "category":
                predictions[pred_index]["category"],
            "iou": float(iou)
        })

    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    class_counts = {
        category: {"tp": 0, "fp": 0, "fn": 0}
        for category in PII_CLASSES
    }

    for match in matches:

        class_counts[match["category"]]["tp"] += 1

    for index, prediction in enumerate(predictions):

        if index not in matched_predictions:

            class_counts[
                prediction["category"]
            ]["fp"] += 1

    for index, target in enumerate(ground_truth):

        if index not in matched_ground_truth:

            class_counts[
                target["category"]
            ]["fn"] += 1

    per_class = {
        category: calculate_metrics(**counts)
        for category, counts in class_counts.items()
    }

    result = calculate_metrics(tp, fp, fn)

    result.update({
        "matches": matches,
        "per_class": per_class,
        "prediction_count": len(predictions),
        "ground_truth_count": len(ground_truth),
        "mean_matched_iou": (
            sum(match["iou"] for match in matches) / tp
            if tp else 0.0
        )
    })

    return result


def aggregate_metrics(document_results):
    """Aggregate counts before calculating micro metrics."""

    return calculate_metrics(
        sum(result["tp"] for result in document_results),
        sum(result["fp"] for result in document_results),
        sum(result["fn"] for result in document_results)
    )


def aggregate_per_class(document_results):
    """Aggregate detection metrics separately by PII class."""

    return {
        category: calculate_metrics(
            sum(
                result["per_class"][category]["tp"]
                for result in document_results
            ),
            sum(
                result["per_class"][category]["fp"]
                for result in document_results
            ),
            sum(
                result["per_class"][category]["fn"]
                for result in document_results
            )
        )
        for category in PII_CLASSES
    }
