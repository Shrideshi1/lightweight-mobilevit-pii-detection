
from pathlib import Path
import json
import time
import math
from collections import Counter

import torch
import gradio as gr

from PIL import Image, ImageDraw
from transformers import MobileViTConfig, MobileViTModel

from mobilevit_model import (
    MultiScaleFeatureFusion,
    PIIDetectionHead,
    MobileViTPIIDetector
)

from mobilevit_inference import (
    preprocess_document_mobilevit,
    decode_pii_predictions,
    apply_pii_nms,
    inverse_letterbox_box
)

from ocr_ner_optimized import ocr_words, detect_pii


APP_DIR = Path(__file__).resolve().parent

with open(APP_DIR / "model_config.json") as f:
    CONFIG = json.load(f)

DEVICE = torch.device("cpu")

INPUT_SIZE = CONFIG["input_size"]
GRID_SIZE = CONFIG["grid_size"]
PII_CLASSES = CONFIG["pii_classes"]

PRIMARY_THRESHOLD = CONFIG[
    "primary_configuration"
]["confidence_threshold"]

PRIVACY_THRESHOLD = CONFIG[
    "privacy_configuration"
]["confidence_threshold"]

NMS_THRESHOLD = CONFIG["nms_iou_threshold"]

torch.set_num_threads(1)

COLORS = {
    "PERSON": "#dc2626",
    "EMAIL": "#2563eb",
    "PHONE": "#059669",
    "ADDRESS": "#9333ea",
    "DOB": "#ea580c",
    "ID_NUMBER": "#0891b2",
    "ACCOUNT_NUMBER": "#be185d"
}


def load_model():

    backbone_config = MobileViTConfig.from_pretrained(
        CONFIG["backbone"]
    )

    backbone = MobileViTModel(backbone_config)

    fusion = MultiScaleFeatureFusion(
        out_channels=64
    )

    head = PIIDetectionHead(
        in_channels=64,
        num_classes=len(PII_CLASSES)
    )

    model = MobileViTPIIDetector(
        backbone=backbone,
        fusion_module=fusion,
        detection_head=head
    )

    checkpoint = torch.load(
        APP_DIR / "mobilevit_pii_final.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    assert sum(
        p.numel() for p in model.parameters()
    ) == CONFIG["total_parameters"]

    return model


MODEL = load_model()


@torch.inference_mode()
def run_mobilevit(image, threshold):

    image = image.convert("RGB")

    width, height = image.size

    empty_boxes = torch.empty(
        (0, 4), dtype=torch.float32
    )

    tensor, _, _ = preprocess_document_mobilevit(
        image,
        empty_boxes,
        image_size=INPUT_SIZE
    )

    predictions = MODEL(
        tensor.unsqueeze(0).to(DEVICE)
    )

    detections = decode_pii_predictions(
        predictions,
        score_threshold=threshold,
        top_k=GRID_SIZE * GRID_SIZE
    )[0]

    detections = apply_pii_nms(
        detections,
        iou_threshold=NMS_THRESHOLD
    )

    results = []

    for item in detections:

        box = inverse_letterbox_box(
            item["box"],
            original_width=width,
            original_height=height,
            image_size=INPUT_SIZE
        )

        results.append({
            "category": item["label"],
            "bbox": [float(v) for v in box],
            "confidence": float(item["score"])
        })

    return results


def run_ocr(image):

    words = ocr_words(image.convert("RGB"))

    detections = detect_pii(
        words,
        use_labels=True,
        use_ner=True
    )

    return [
        {
            "category": item["category"],
            "bbox": [
                float(v) for v in item["bbox"]
            ],
            "confidence": None
        }
        for item in detections
    ]





import pandas as pd
from PIL import ImageFont

SAMPLE_DIR = APP_DIR / "samples"

CONFIGURATION_LABELS = {
    "Balanced Detection (0.80)": "MobileViT Primary",
    "High Recall (0.75)": "MobileViT Privacy",
    "OCR+NER Optimized (PSM 11)": "OCR+NER Optimized"
}

TABLE_HEADERS = [
    "No.",
    "Category",
    "Confidence",
    "Bounding Box (pixels)"
]


# --------------------------------------------------
# Visualization
# --------------------------------------------------

def render_results(image, detections):

    annotated = image.copy()
    redacted = image.copy()

    annotation_draw = ImageDraw.Draw(annotated)
    redaction_draw = ImageDraw.Draw(redacted)

    width, height = image.size

    font_size = max(18, round(width * 0.024))

    try:
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf",
            font_size
        )
    except OSError:
        font = ImageFont.load_default()

    occupied_labels = []

    def overlaps(a, b):

        return (
            a[0] < b[2]
            and a[2] > b[0]
            and a[1] < b[3]
            and a[3] > b[1]
        )

    for index, item in enumerate(detections, start=1):

        x1, y1, x2, y2 = item["bbox"]

        box = [
            max(0, min(width - 1, math.floor(x1))),
            max(0, min(height - 1, math.floor(y1))),
            max(0, min(width - 1, math.ceil(x2))),
            max(0, min(height - 1, math.ceil(y2)))
        ]

        if box[2] <= box[0] or box[3] <= box[1]:
            continue

        color = COLORS.get(
            item["category"], "#dc2626"
        )

        # Thin detection boundary

        annotation_draw.rectangle(
            box,
            outline=color,
            width=1
        )

        # Opaque redaction preview

        # Redaction-only safety margin
        padding = 5

        redaction_box = [
            max(0, box[0] - padding),
            max(0, box[1] - padding),
            min(width - 1, box[2] + padding),
            min(height - 1, box[3] + padding)
        ]

        redaction_draw.rectangle(
            redaction_box,
            fill="black"
        )

        # Numbered markers instead of long labels

        label = str(index)

        bounds = annotation_draw.textbbox(
            (0, 0),
            label,
            font=font
        )

        label_width = bounds[2] - bounds[0] + 8
        label_height = bounds[3] - bounds[1] + 6

        candidates = [
            (box[0], box[1] - label_height - 2),
            (box[2] + 3, box[1]),
            (box[0] - label_width - 3, box[1]),
            (box[0], box[3] + 3)
        ]

        # Additional positions for overlapping detections

        for offset in range(1, 10):

            candidates.append((
                box[0] + offset * (label_width + 3),
                box[1] - label_height - 2
            ))

        chosen = None

        for lx, ly in candidates:

            lx = max(
                0, min(width - label_width, lx)
            )

            ly = max(
                0, min(height - label_height, ly)
            )

            candidate = [
                lx,
                ly,
                lx + label_width,
                ly + label_height
            ]

            if not any(
                overlaps(candidate, existing)
                for existing in occupied_labels
            ):

                chosen = candidate
                break

        if chosen is None:
            continue

        occupied_labels.append(chosen)

        annotation_draw.rectangle(
            chosen,
            fill=color
        )

        annotation_draw.text(
            (
                chosen[0] + 4 - bounds[0],
                chosen[1] + 3 - bounds[1]
            ),
            label,
            font=font,
            fill="white"
        )

    return annotated, redacted


# --------------------------------------------------
# Detection tables
# --------------------------------------------------

def create_detection_table(detections):

    rows = []

    for index, item in enumerate(detections, start=1):

        confidence = item.get("confidence")

        rows.append({
            "No.": index,

            "Category": item["category"],

            "Confidence": (
                f"{confidence:.2%}"
                if confidence is not None
                else "N/A"
            ),

            "Bounding Box (pixels)": ", ".join(
                f"{v:.1f}" for v in item["bbox"]
            )
        })

    return pd.DataFrame(
        rows,
        columns=TABLE_HEADERS
    )


# --------------------------------------------------
# Model execution
# --------------------------------------------------

def process_document(image, configuration):

    if image is None:
        raise gr.Error(
            "Please upload or select a document."
        )

    image = image.convert("RGB")

    configuration = CONFIGURATION_LABELS.get(
        configuration,
        configuration
    )

    start = time.perf_counter()

    if configuration == "MobileViT Primary":

        detections = run_mobilevit(
            image,
            PRIMARY_THRESHOLD
        )

        display_name = "MobileViT — Balanced"

    elif configuration == "MobileViT Privacy":

        detections = run_mobilevit(
            image,
            PRIVACY_THRESHOLD
        )

        display_name = "MobileViT — High Recall"

    elif configuration == "OCR+NER Optimized":

        detections = run_ocr(image)

        display_name = "OCR+NER — Optimized"

    else:
        raise ValueError("Unknown configuration.")

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    annotated, redacted = render_results(
        image,
        detections
    )

    table = create_detection_table(detections)

    counts = Counter(
        item["category"] for item in detections
    )

    summary = f"""
### {display_name}

| Metric | Result |
|---|---:|
| Detected regions | {len(detections)} |
| Processing time | {elapsed_ms:.1f} ms |
| Inference device | CPU |
"""

    for category in PII_CLASSES:

        summary += (
            f"| {category} | {counts[category]} |\n"
        )

    return annotated, redacted, table, summary


def analyze(image, configuration):

    return process_document(
        image,
        configuration
    )


def compare(image, configuration):

    mv_image, mv_redacted, mv_table, mv_summary = (
        process_document(image, configuration)
    )

    ocr_image, ocr_redacted, ocr_table, ocr_summary = (
        process_document(
            image,
            "OCR+NER Optimized"
        )
    )

    return (
        mv_image,
        ocr_image,
        mv_redacted,
        ocr_redacted,
        mv_table,
        ocr_table,
        mv_summary,
        ocr_summary
    )




def consolidate_summaries(mv_summary, ocr_summary):

    def extract_metrics(summary):

        metrics = {}

        for line in summary.splitlines():

            if line.strip().startswith("|"):

                cells = [
                    cell.strip()
                    for cell in line.strip().strip("|").split("|")
                ]

                if len(cells) == 2:
                    metrics[cells[0]] = cells[1]

        return metrics

    mv = extract_metrics(mv_summary)
    ocr = extract_metrics(ocr_summary)

    mv_time = float(
        mv["Processing time"].replace("ms", "").strip()
    )

    ocr_time = float(
        ocr["Processing time"].replace("ms", "").strip()
    )

    mv_name = (
        "MobileViT — High Recall"
        if "High Recall" in mv_summary
        else "MobileViT — Balanced"
    )

    result = f"""
### Model Comparison

| Metric | {mv_name} | OCR+NER — Optimized |
|---|---:|---:|
| Detected regions | {mv["Detected regions"]} | {ocr["Detected regions"]} |
| Processing time | {mv_time:.1f} ms | {ocr_time:.1f} ms |
| Inference device | CPU | CPU |
"""

    for category in PII_CLASSES:

        result += (
            f"| {category} | "
            f"{mv.get(category, '0')} | "
            f"{ocr.get(category, '0')} |\\n"
        ).replace("\\n", "\n")

    if mv_time > 0 and ocr_time > 0:

        reduction = (
            (ocr_time - mv_time) / ocr_time
        ) * 100

        speedup = ocr_time / mv_time

        if reduction >= 0:

            result += f"""

### Processing Efficiency

- **MobileViT latency reduction:** {reduction:.1f}%
- **CPU speedup:** {speedup:.2f}x
"""

        else:

            result += f"""

### Processing Efficiency

- **MobileViT processing time:** {-reduction:.1f}% higher
  than OCR+NER for this document.
"""

    result += """

**Note:** Detection counts represent model predictions,
not verified true positives. Processing times are
individual measurements and may vary between runs.
"""

    return result



def load_sample(sample_name):

    path = SAMPLE_DIR / (
        sample_name.lower() + ".png"
    )

    with Image.open(path) as image:
        return image.convert("RGB")


# --------------------------------------------------
# Dashboard styling
# --------------------------------------------------

ICON_BUTTON_JS = """
() => {
    function fixIconButtons() {

        // Notification dark theme
        document.querySelectorAll(
            '.toast-body[role="status"]'
        ).forEach(el => {
            el.style.setProperty(
                "background", "#202938", "important"
            );
            el.style.setProperty(
                "background-color", "#202938", "important"
            );
            el.style.setProperty(
                "color", "#e2e8f0", "important"
            );
            el.style.setProperty(
                "border-color", "#475569", "important"
            );
        });


        // Settings and API dialog background
        document.querySelectorAll(
            '.api-docs-wrap[role="document"]'
        ).forEach(el => {
            el.style.setProperty(
                "background", "#202938", "important"
            );
            el.style.setProperty(
                "background-color", "#202938", "important"
            );
            el.style.setProperty(
                "color", "#e2e8f0", "important"
            );
        });

        // Settings history controls
        document.querySelectorAll(
            '.api-docs-wrap[role="document"] a, ' +
            '.api-docs-wrap[role="document"] button, ' +
            '.api-docs-wrap[role="document"] [role="button"]'
        ).forEach(el => {
            const text = el.textContent.trim();

            if (
                text.includes("View run history") ||
                (
                    el.tagName === "BUTTON" &&
                    text.includes("This browser")
                )
            ) {
                el.style.setProperty(
                    "background", "#111827", "important"
                );
                el.style.setProperty(
                    "background-color", "#111827", "important"
                );
                el.style.setProperty(
                    "border-color", "#475569", "important"
                );
                el.style.setProperty(
                    "color",
                    text.includes("View run history")
                        ? "#f97316"
                        : "#e2e8f0",
                    "important"
                );
            }
        });

        document.querySelectorAll(
            "button.icon-button"
        ).forEach(btn => {
            const parent = btn.parentElement;

            if (parent) {
                parent.style.setProperty(
                    "background", "#202938", "important"
                );

                parent.style.setProperty(
                    "background-color", "#202938", "important"
                );

                parent.style.setProperty(
                    "gap", "0px", "important"
                );
            }

            btn.style.setProperty(
                "margin", "0px", "important"
            );

            const styles = {
                "--bg-color": "#202938",
                "--border-color": "#475569",
                "background": "#202938",
                "color": "#cbd5e1"
            };

            for (const [property, value] of Object.entries(styles)) {
                if (
                    btn.style.getPropertyValue(property) !== value ||
                    btn.style.getPropertyPriority(property) !== "important"
                ) {
                    btn.style.setProperty(
                        property, value, "important"
                    );
                }
            }
        });
    }

    fixIconButtons();

    const observer = new MutationObserver(fixIconButtons);

    observer.observe(document.body, {
        childList: true,
        subtree: true
    });
}
"""

CUSTOM_CSS = """
.gradio-container {
    max-width: 1600px !important;
    margin: 0 auto !important;
    padding: 24px !important;
    background: #090d16 !important;
    color-scheme: dark;
}

body, gradio-app {
    background: #090d16 !important;
}

#hero {
    background: linear-gradient(
        120deg, #202938, #151b28
    );
    border: 1px solid #455166;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 12px;
}

#hero h1 {
    color: #ffffff;
    font-size: 30px;
    margin: 8px 0;
}

#hero h3 {
    color: #fb923c;
    margin: 8px 0;
}

#hero p {
    color: #cbd5e1;
}

.dashboard-panel {
    background: #202938 !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

.dashboard-panel h3 {
    color: #fb923c !important;
}

.run-button {
    background: #ea580c !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    min-height: 46px;
}

.document-preview img {
    object-fit: contain !important;
}

.document-preview {
    background: #111827 !important;
}

.gradio-container table {
    font-size: 13px !important;
}

.gradio-container th {
    color: #fb923c !important;
}

.gradio-container td {
    white-space: nowrap !important;
}

@media (max-width: 768px) {
    .gradio-container {
        padding: 10px !important;
    }

    #hero {
        padding: 14px;
    }
}
"""


CUSTOM_CSS += '\n\n/* Dashboard width correction */\n\n.gradio-container,\n.gradio-container .main,\n.gradio-container .wrap,\n.gradio-container .contain {\n    max-width: 1600px !important;\n}\n\n.gradio-container {\n    width: 95% !important;\n    margin: 0 auto !important;\n}\n\n.gradio-container .main,\n.gradio-container .contain {\n    width: 100% !important;\n}\n\n/* Radio button contrast correction */\n\n.gradio-container label:has(input[type="radio"]) {\n    background: #111827 !important;\n    color: #f1f5f9 !important;\n    border: 1px solid #475569 !important;\n    border-radius: 6px !important;\n}\n\n.gradio-container label:has(input[type="radio"]) span {\n    color: #f1f5f9 !important;\n}\n\n.gradio-container label:has(input[type="radio"]:checked) {\n    background: #38271c !important;\n    border-color: #fb923c !important;\n}\n\n/* Component labels */\n\n.gradio-container legend,\n.gradio-container .block-label,\n.gradio-container .block-label span {\n    color: #e2e8f0 !important;\n}\n\n.gradio-container .block-label {\n    background: #202938 !important;\n}\n\n/* Sample document buttons */\n\n.dashboard-panel button:not(.run-button) {\n    background: #334155 !important;\n    color: #f1f5f9 !important;\n    border-color: #64748b !important;\n}\n\n.dashboard-panel button:not(.run-button):hover {\n    background: #475569 !important;\n}\n\n/* Tab visibility */\n\n.gradio-container [role="tab"] {\n    color: #cbd5e1 !important;\n}\n\n.gradio-container [role="tab"][aria-selected="true"] {\n    color: #fb923c !important;\n}\n\n/* Table readability */\n\n.gradio-container table td {\n    background: #111827 !important;\n    color: #e2e8f0 !important;\n}\n\n.gradio-container table th {\n    background: #202938 !important;\n    color: #fb923c !important;\n}\n'


CUSTOM_CSS += '\n\n.gradio-container {\n    --table-text-color: #e2e8f0 !important;\n    --table-border-color: #475569 !important;\n    --table-even-background-fill: #182131 !important;\n    --table-odd-background-fill: #202938 !important;\n    --table-row-focus: #334155 !important;\n    --table-row-focus-dark: #334155 !important;\n    --table-selected-background-fill: #334155 !important;\n    --block-title-text-color: #e2e8f0 !important;\n    --block-label-text-color: #e2e8f0 !important;\n    --block-label-background-fill: #202938 !important;\n    --body-text-color: #e2e8f0 !important;\n    --body-text-color-subdued: #cbd5e1 !important;\n}\n\n/* Dataframe headers */\n\n.gradio-container th,\n.gradio-container th *,\n.gradio-container [role="columnheader"],\n.gradio-container [role="columnheader"] * {\n    background-color: #202938 !important;\n    color: #fb923c !important;\n    font-weight: 600 !important;\n}\n\n/* Dataframe cells */\n\n.gradio-container td,\n.gradio-container td *,\n.gradio-container [role="gridcell"],\n.gradio-container [role="gridcell"] * {\n    background-color: #111827 !important;\n    color: #e2e8f0 !important;\n    border-color: #475569 !important;\n    font-size: 14px !important;\n}\n\n/* Image component labels */\n\n.gradio-container .block-label,\n.gradio-container .block-label *,\n.gradio-container .document-preview label,\n.gradio-container .document-preview label * {\n    background-color: #202938 !important;\n    color: #f1f5f9 !important;\n}\n\n/* Radio group titles */\n\n.gradio-container legend,\n.gradio-container legend * {\n    color: #e2e8f0 !important;\n}\n'


CUSTOM_CSS += '\n\n#comparison-summary table {\n    width: 100% !important;\n    border-collapse: collapse !important;\n}\n\n#comparison-summary th,\n#comparison-summary td {\n    padding: 12px 18px !important;\n    font-size: 15px !important;\n}\n\n#comparison-summary th:first-child {\n    width: 40%;\n}\n\n.gradio-container button[aria-label="Share"],\n.gradio-container button[title="Share"] {\n    display: none !important;\n}\n'


def build_theme():

    return gr.themes.Base(
        primary_hue="orange",
        neutral_hue="slate"
    ).set(
        body_background_fill="#090d16",
        body_background_fill_dark="#090d16",
        body_text_color="#e2e8f0",
        body_text_color_dark="#e2e8f0",
        block_background_fill="#202938",
        block_background_fill_dark="#202938",
        block_border_color="#475569",
        block_border_color_dark="#475569",
        block_label_text_color="#e2e8f0",
        block_label_text_color_dark="#e2e8f0",
        input_background_fill="#111827",
        input_background_fill_dark="#111827"
    )


# --------------------------------------------------
# Dashboard interface
# --------------------------------------------------

def build_demo():

    with gr.Blocks(
        title="Document PII Detection | DATA 785"
    ) as demo:

        gr.HTML("""
        <div id="hero">

            <div style="
                color:#fb923c;
                font-size:13px;
                font-weight:700;
                letter-spacing:2px;">
                DATA 785 — DEEP LEARNING PROJECT
            </div>

            <h1>Document PII Detection</h1>

            <h3>
                Lightweight MobileViT vs. OCR + NER
            </h3>

            <p>
                Visual PII detection, text-based entity
                recognition and experimental redaction.
            </p>

        </div>
        """)

        gr.Markdown(
            "**Research prototype:** Use synthetic or "
            "non-sensitive documents only. Complete PII "
            "removal is not guaranteed."
        )

        with gr.Row(equal_height=False):

            with gr.Column(
                scale=3,
                elem_classes=["dashboard-panel"]
            ):

                gr.Markdown(
                    "### 01 / Select Document"
                )

                input_image = gr.Image(
                    label="Document Image",
                    type="pil",
                    image_mode="RGB",
                    sources=["upload", "clipboard"],
                    value=load_sample("Diverse"),
                    height=360,
                    elem_classes=["document-preview"]
                )

                gr.Markdown("**Synthetic samples**")

                with gr.Row():

                    original_button = gr.Button(
                        "Original"
                    )

                    diverse_button = gr.Button(
                        "Diverse"
                    )

                    table_button = gr.Button(
                        "Table"
                    )

            with gr.Column(
                scale=2,
                elem_classes=["dashboard-panel"]
            ):

                gr.Markdown(
                    "### 02 / Detection Configuration"
                )

                mode = gr.Radio(
                    choices=[
                        "Side-by-Side Comparison",
                        "Single Model"
                    ],
                    value="Side-by-Side Comparison",
                    label="Analysis Mode"
                )

                configuration = gr.Radio(
                    choices=[
                        ("MobileViT - Balanced Detection (0.80)",
                         "Balanced Detection (0.80)"),
                        ("MobileViT - High Recall (0.75)",
                         "High Recall (0.75)")
                    ],
                    value="Balanced Detection (0.80)",
                    label="MobileViT Configuration"
                )

                gr.Markdown("""
**Balanced:** Prioritizes overall F1 score.

**High Recall:** Attempts to detect more PII,
with potentially more false positives.

**OCR+NER:** Tesseract PSM 11, spaCy NER,
regex and field-label rules.
""")

                run_button = gr.Button(
                    "Run Detection",
                    variant="primary",
                    elem_classes=["run-button"]
                )

        gr.Markdown("## 03 / Analysis Results")

        with gr.Tabs():

            with gr.Tab("Detection Results"):

                with gr.Row(equal_height=False):

                    with gr.Column(
                        elem_classes=["dashboard-panel"]
                    ):

                        left_title = gr.Markdown(
                            "### MobileViT"
                        )

                        left_image = gr.Image(
                            label="Detected PII Regions",
                            height=650,
                            interactive=False,
                            buttons=["download", "fullscreen"],
                            elem_classes=[
                                "document-preview"
                            ]
                        )

                        left_table = gr.Dataframe(
                            headers=TABLE_HEADERS,
                            interactive=False,
                            wrap=False
                        )

                    with gr.Column(
                        elem_classes=["dashboard-panel"]
                    ) as right_panel:

                        gr.Markdown(
                            "### OCR+NER Optimized"
                        )

                        right_image = gr.Image(
                            label="Detected PII Regions",
                            height=650,
                            interactive=False,
                            buttons=["download", "fullscreen"],
                            elem_classes=[
                                "document-preview"
                            ]
                        )

                        right_table = gr.Dataframe(
                            headers=TABLE_HEADERS,
                            interactive=False,
                            wrap=False
                        )

                gr.Markdown(
                    "Numbered markers correspond to "
                    "the detection tables. OCR+NER "
                    "does not provide confidence scores "
                    "comparable to MobileViT."
                )

            with gr.Tab("Redaction Previews"):

                gr.Markdown(
                    "**Warning:** These previews may "
                    "contain undetected or partially "
                    "redacted PII."
                )

                with gr.Row():

                    left_redacted = gr.Image(
                        label="Model Redaction",
                        height=650,
                        buttons=["download", "fullscreen"],
                        interactive=False
                    )

                    right_redacted = gr.Image(
                        label="OCR+NER Redaction",
                        height=650,
                        buttons=["download", "fullscreen"],
                        interactive=False
                    )

            with gr.Tab("Comparison Summary"):

                with gr.Column(
                    elem_id="comparison-summary"
                ):

                    left_summary = gr.Markdown()

                    right_summary = gr.Markdown(
                        visible=False
                    )

        gr.Markdown("""
---

**MobileViT:** 1,112,124 parameters |
**Input:** 512 × 512 |
**Inference:** CPU

Supported categories: PERSON, EMAIL, PHONE,
ADDRESS, DOB, ID_NUMBER and ACCOUNT_NUMBER.
""")

        # Update available configurations by mode

        def update_mode(selected_mode):

            choices = [
                ("MobileViT - Balanced Detection (0.80)",
                 "Balanced Detection (0.80)"),
                ("MobileViT - High Recall (0.75)",
                 "High Recall (0.75)")
            ]

            if selected_mode == "Single Model":

                choices.append(
                    ("OCR+NER Optimized (PSM 11)",
                     "OCR+NER Optimized (PSM 11)")
                )

            return gr.update(
                choices=choices,
                value=choices[0][1],
                label=(
                    "Detection Model"
                    if selected_mode == "Single Model"
                    else "MobileViT Configuration"
                )
            )

        mode.change(
            fn=update_mode,
            inputs=mode,
            outputs=configuration
        )

        # Built-in sample actions

        original_button.click(
            fn=lambda: load_sample("Original"),
            outputs=input_image
        )

        diverse_button.click(
            fn=lambda: load_sample("Diverse"),
            outputs=input_image
        )

        table_button.click(
            fn=lambda: load_sample("Table"),
            outputs=input_image
        )

        # Unified dashboard callback

        def run_dashboard(
            image,
            selected_mode,
            selected_configuration
        ):

            if selected_mode == "Single Model":

                annotated, redacted, table, summary = (
                    analyze(
                        image,
                        selected_configuration
                    )
                )

                return (
                    annotated,
                    None,
                    redacted,
                    gr.update(value=None, visible=False),
                    table,
                    pd.DataFrame(columns=TABLE_HEADERS),
                    summary,
                    "",
                    gr.update(visible=False),
                    (
                        f"### MobileViT — {selected_configuration}"
                        if selected_configuration in (
                            "Balanced Detection (0.80)",
                            "High Recall (0.75)"
                        )
                        else f"### {selected_configuration}"
                    )
                )

            results = compare(
                image,
                selected_configuration
            )

            return (
                results[0],
                results[1],
                results[2],
                gr.update(
                    value=results[3],
                    visible=True
                ),
                results[4],
                results[5],
                consolidate_summaries(
                    results[6],
                    results[7]
                ),
                "",
                gr.update(visible=True),
                f"### MobileViT — {selected_configuration}"
            )

        run_button.click(
            fn=run_dashboard,
            inputs=[
                input_image,
                mode,
                configuration
            ],
            outputs=[
                left_image,
                right_image,
                left_redacted,
                right_redacted,
                left_table,
                right_table,
                left_summary,
                right_summary,
                right_panel,
                left_title
            ]
        )

    return demo


if __name__ == "__main__":

    demo = build_demo()

    demo.launch(
        share=False,
        css=CUSTOM_CSS,
        js=ICON_BUTTON_JS,
        theme=build_theme()
    )
