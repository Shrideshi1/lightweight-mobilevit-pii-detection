from PIL import ImageDraw
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

INPUT_SIZE = 512
GRID_SIZE = 64
ID_TO_CLASS = {0: 'PERSON', 1: 'EMAIL', 2: 'PHONE', 3: 'ADDRESS', 4: 'DOB', 5: 'ID_NUMBER', 6: 'ACCOUNT_NUMBER'}

def preprocess_document(image, boxes, image_size=INPUT_SIZE):
    """
    Resize a document with preserved aspect ratio,
    add white padding, and transform normalized boxes.
    """

    original_width, original_height = image.size

    # Calculate resize dimensions
    scale = min(
        image_size / original_width,
        image_size / original_height
    )

    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    resized_image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # Create white square canvas
    padded_image = Image.new(
        "RGB",
        (image_size, image_size),
        color=(255, 255, 255)
    )

    pad_x = (image_size - new_width) // 2
    pad_y = (image_size - new_height) // 2

    padded_image.paste(
        resized_image,
        (pad_x, pad_y)
    )

    # Convert normalized boxes to resized/padded coordinates
    transformed_boxes = boxes.clone().float()

    if transformed_boxes.numel() > 0:
        transformed_boxes[:, [0, 2]] *= original_width
        transformed_boxes[:, [1, 3]] *= original_height

        transformed_boxes[:, [0, 2]] *= (
            new_width / original_width
        )
        transformed_boxes[:, [1, 3]] *= (
            new_height / original_height
        )

        transformed_boxes[:, [0, 2]] += pad_x
        transformed_boxes[:, [1, 3]] += pad_y

        transformed_boxes /= image_size
        transformed_boxes.clamp_(0, 1)

    # Convert to tensor in [0, 1]
    image_array = np.asarray(
        padded_image,
        dtype=np.float32
    ).copy() / 255.0

    image_tensor = torch.from_numpy(
        image_array
    ).permute(2, 0, 1)

    return image_tensor, transformed_boxes, padded_image

def preprocess_document_mobilevit(
    image,
    boxes,
    image_size=INPUT_SIZE
):
    # Existing aspect-ratio-preserving preprocessing
    image_tensor, transformed_boxes, padded_image = (
        preprocess_document(
            image,
            boxes,
            image_size=image_size
        )
    )

    # MobileViT pretrained processor expects BGR order
    # Convert RGB tensor to BGR
    image_tensor = image_tensor[[2, 1, 0], :, :]

    return image_tensor, transformed_boxes, padded_image

def decode_pii_predictions(
    predictions,
    score_threshold=0.30,
    top_k=100
):
    """
    Convert raw model outputs into PII detections.

    Returns a list of detections for each image.
    Each detection contains:
      box, label, score, objectness, class_probability
    """

    objectness = torch.sigmoid(
        predictions["objectness_logits"]
    )[:, 0]

    class_probabilities = torch.softmax(
        predictions["class_logits"],
        dim=1
    )

    class_confidence, class_ids = (
        class_probabilities.max(dim=1)
    )

    # Combine objectness and class confidence
    scores = objectness * class_confidence

    boxes = decode_grid_boxes(
        predictions["box_logits"],
        grid_size=GRID_SIZE
    ).clamp(0.0, 1.0)

    batch_detections = []

    for image_idx in range(scores.shape[0]):

        flat_scores = scores[image_idx].reshape(-1)

        candidate_indices = torch.nonzero(
            flat_scores >= score_threshold
        ).flatten()

        if candidate_indices.numel() > 0:

            candidate_scores = flat_scores[
                candidate_indices
            ]

            order = torch.argsort(
                candidate_scores,
                descending=True
            )[:top_k]

            selected_indices = candidate_indices[order]

        else:
            selected_indices = candidate_indices

        image_detections = []

        for flat_idx in selected_indices.tolist():

            gy = flat_idx // GRID_SIZE
            gx = flat_idx % GRID_SIZE

            box = boxes[
                image_idx, gy, gx
            ].detach().cpu().tolist()

            label_id = int(
                class_ids[image_idx, gy, gx].item()
            )

            image_detections.append({
                "box": box,
                "label": ID_TO_CLASS[label_id],
                "label_id": label_id,
                "score": float(
                    scores[image_idx, gy, gx].item()
                ),
                "objectness": float(
                    objectness[image_idx, gy, gx].item()
                ),
                "class_probability": float(
                    class_confidence[image_idx, gy, gx].item()
                )
            })

        batch_detections.append(image_detections)

    return batch_detections

def apply_pii_nms(detections, iou_threshold=0.5):

    if not detections:
        return []

    remaining = sorted(
        detections,
        key=lambda d: d["score"],
        reverse=True
    )

    kept = []

    while remaining:

        best = remaining.pop(0)
        kept.append(best)

        filtered = []

        for candidate in remaining:

            # Do not suppress different PII categories
            if candidate["label_id"] != best["label_id"]:
                filtered.append(candidate)
                continue

            overlap = calculate_iou(
                best["box"],
                candidate["box"]
            )

            if overlap <= iou_threshold:
                filtered.append(candidate)

        remaining = filtered

    return kept

def inverse_letterbox_box(box, original_width, original_height,
                          image_size=512):

    scale = min(
        image_size / original_width,
        image_size / original_height
    )

    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    pad_x = (image_size - new_width) // 2
    pad_y = (image_size - new_height) // 2

    x1, y1, x2, y2 = box

    # Normalized -> padded image pixels
    x1, x2 = x1 * image_size, x2 * image_size
    y1, y2 = y1 * image_size, y2 * image_size

    # Remove padding and undo resizing
    x1 = (x1 - pad_x) * original_width / new_width
    x2 = (x2 - pad_x) * original_width / new_width

    y1 = (y1 - pad_y) * original_height / new_height
    y2 = (y2 - pad_y) * original_height / new_height

    # Clip to original document boundaries
    return [
        max(0, min(original_width, x1)),
        max(0, min(original_height, y1)),
        max(0, min(original_width, x2)),
        max(0, min(original_height, y2))
    ]

def decode_grid_boxes(box_logits, grid_size=GRID_SIZE):
    """
    Decode [dx, dy, w, h] predictions into normalized
    [x1, y1, x2, y2] bounding boxes.

    Input shape:  [B, 4, H, W]
    Output shape: [B, H, W, 4]
    """

    batch_size, channels, height, width = box_logits.shape

    assert channels == 4
    assert height == grid_size
    assert width == grid_size

    device = box_logits.device
    dtype = box_logits.dtype

    # Grid-cell coordinates
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij"
    )

    # Convert logits to bounded offsets and dimensions
    values = torch.sigmoid(
        box_logits.permute(0, 2, 3, 1)
    )

    dx = values[..., 0]
    dy = values[..., 1]
    box_width = values[..., 2]
    box_height = values[..., 3]

    # Center must lie inside its corresponding grid cell
    center_x = (grid_x.unsqueeze(0) + dx) / width
    center_y = (grid_y.unsqueeze(0) + dy) / height

    # Convert center-width-height to corner coordinates
    x1 = center_x - box_width / 2
    y1 = center_y - box_height / 2
    x2 = center_x + box_width / 2
    y2 = center_y + box_height / 2

    decoded_boxes = torch.stack(
        [x1, y1, x2, y2],
        dim=-1
    )

    return decoded_boxes


def calculate_iou(box_a, box_b):
    """IoU for normalized xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(
        0.0, float(box_a[3] - box_a[1])
    )
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(
        0.0, float(box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def detect_pii_mobilevit(image, model, device="cpu",
                         confidence_threshold=0.65,
                         nms_iou_threshold=0.5):

    if image is None:
        return None, []

    image = image.convert("RGB")
    width, height = image.size

    empty_boxes = torch.empty((0, 4), dtype=torch.float32)

    image_tensor, _, _ = preprocess_document_mobilevit(
        image, empty_boxes, image_size=INPUT_SIZE
    )

    model.eval()

    with torch.inference_mode():
        predictions = model(
            image_tensor.unsqueeze(0).to(device)
        )

        detections = decode_pii_predictions(
            predictions,
            score_threshold=confidence_threshold
        )[0]

        detections = apply_pii_nms(
            detections,
            iou_threshold=nms_iou_threshold
        )

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    results = []

    for detection in detections:
        x1, y1, x2, y2 = inverse_letterbox_box(
            detection["box"],
            original_width=width,
            original_height=height,
            image_size=INPUT_SIZE
        )

        label = detection["label"]
        confidence = float(detection["score"])

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 16)),
            f"{label}: {confidence:.2f}",
            fill="red",
            stroke_width=1,
            stroke_fill="white"
        )

        results.append({
            "category": label,
            "confidence": round(confidence, 4),
            "box": [
                round(float(v), 1)
                for v in [x1, y1, x2, y2]
            ]
        })

    return annotated, results
