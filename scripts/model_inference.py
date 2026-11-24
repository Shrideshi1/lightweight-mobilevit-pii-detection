"""Shared CPU inference for the final PII detection models.

Reuses the packaged model architecture, inference functions,
original OCR baseline and optimized OCR implementation.

No training or threshold selection is performed.
"""

import importlib.util
import sys

import torch
from PIL import Image
from transformers import MobileViTConfig, MobileViTModel

from common import (
    ROOT,
    APP_DIR,
    PRIMARY_THRESHOLD,
    PRIVACY_THRESHOLD,
    NMS_IOU_THRESHOLD,
    load_model_config,
    verify_model
)


CONFIGURATIONS = (
    "MobileViT Primary",
    "MobileViT Privacy",
    "OCR Original",
    "OCR Optimized"
)


def load_module(module_name, module_path):
    """Load a packaged Python module from its file path."""

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path
    )

    if spec is None or spec.loader is None:

        raise ImportError(
            f"Cannot load module: {module_path}"
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


def configure_cpu():
    """Configure single-threaded PyTorch CPU execution."""

    torch.set_num_threads(1)

    if torch.get_num_interop_threads() != 1:

        torch.set_num_interop_threads(1)


def open_document(image_path):
    """Load a document as an independent RGB image."""

    with Image.open(image_path) as image:

        return image.convert("RGB")


class InferenceEngine:
    """Load and execute the packaged detection models."""

    def __init__(self):

        configure_cpu()

        self.device = torch.device("cpu")

        self.config = load_model_config()

        self.input_size = int(
            self.config["input_size"]
        )

        self.grid_size = int(
            self.config["grid_size"]
        )

        self.model = None
        self.architecture = None
        self.inference = None

        self.ocr_original = None
        self.ocr_optimized = None


    def load_mobilevit(self):
        """Reconstruct the final model and load its weights."""

        if self.model is not None:

            return self.model

        model_path = verify_model()

        self.architecture = load_module(
            "packaged_mobilevit_architecture",
            APP_DIR / "mobilevit_model.py"
        )

        self.inference = load_module(
            "packaged_mobilevit_inference",
            APP_DIR / "mobilevit_inference.py"
        )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        backbone_config = (
            MobileViTConfig.from_pretrained(
                self.config["backbone"]
            )
        )

        backbone = MobileViTModel(
            backbone_config
        )

        fusion = (
            self.architecture.MultiScaleFeatureFusion(
                out_channels=64
            )
        )

        head = (
            self.architecture.PIIDetectionHead(
                in_channels=64,
                num_classes=len(
                    self.config["pii_classes"]
                )
            )
        )

        model = (
            self.architecture.MobileViTPIIDetector(
                backbone=backbone,
                fusion_module=fusion,
                detection_head=head
            )
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        model.to(self.device)
        model.eval()

        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        if parameter_count != self.config["total_parameters"]:

            raise ValueError(
                "Unexpected MobileViT parameter count."
            )

        self.model = model

        return self.model


    def load_ocr(self, optimized=True):
        """Load the selected packaged OCR implementation."""

        if optimized:

            if self.ocr_optimized is None:

                self.ocr_optimized = load_module(
                    "packaged_ocr_optimized",
                    APP_DIR / "ocr_ner_optimized.py"
                )

            return self.ocr_optimized

        if self.ocr_original is None:

            self.ocr_original = load_module(
                "packaged_ocr_original",
                ROOT / "scripts/ocr_ner_baseline.py"
            )

        return self.ocr_original


    def load_all(self):
        """Load all models before evaluation or timing."""

        self.load_mobilevit()
        self.load_ocr(optimized=False)
        self.load_ocr(optimized=True)


    @torch.inference_mode()
    def run_mobilevit(self, image, threshold):
        """Execute the evaluated MobileViT inference pipeline."""

        model = self.load_mobilevit()

        image = image.convert("RGB")

        width, height = image.size

        empty_boxes = torch.empty(
            (0, 4),
            dtype=torch.float32
        )

        image_tensor, _, _ = (
            self.inference.preprocess_document_mobilevit(
                image,
                empty_boxes,
                image_size=self.input_size
            )
        )

        raw_predictions = model(
            image_tensor.unsqueeze(0).to(self.device)
        )

        detections = (
            self.inference.decode_pii_predictions(
                raw_predictions,
                score_threshold=threshold,
                top_k=self.grid_size * self.grid_size
            )[0]
        )

        detections = self.inference.apply_pii_nms(
            detections,
            iou_threshold=NMS_IOU_THRESHOLD
        )

        predictions = []

        for detection in detections:

            box = self.inference.inverse_letterbox_box(
                detection["box"],
                original_width=width,
                original_height=height,
                image_size=self.input_size
            )

            predictions.append({
                "category": detection["label"],
                "bbox": [float(value) for value in box],
                "confidence": float(detection["score"])
            })

        return predictions


    def run_ocr(self, image, optimized=True):
        """Execute the selected OCR+NER baseline."""

        module = self.load_ocr(
            optimized=optimized
        )

        words = module.ocr_words(
            image.convert("RGB")
        )

        detections = module.detect_pii(
            words,
            use_labels=True,
            use_ner=True
        )

        return [
            {
                "category": detection["category"],
                "bbox": [
                    float(value)
                    for value in detection["bbox"]
                ],
                "confidence": None
            }
            for detection in detections
        ]


    def predict(self, image, configuration):
        """Execute one of the four evaluated configurations."""

        if configuration == "MobileViT Primary":

            return self.run_mobilevit(
                image,
                PRIMARY_THRESHOLD
            )

        if configuration == "MobileViT Privacy":

            return self.run_mobilevit(
                image,
                PRIVACY_THRESHOLD
            )

        if configuration == "OCR Original":

            return self.run_ocr(
                image,
                optimized=False
            )

        if configuration == "OCR Optimized":

            return self.run_ocr(
                image,
                optimized=True
            )

        raise ValueError(
            f"Unknown configuration: {configuration}"
        )
