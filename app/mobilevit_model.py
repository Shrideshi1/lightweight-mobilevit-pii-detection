import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleFeatureFusion(nn.Module):

    def __init__(self, out_channels=64):
        super().__init__()

        # Channel dimensions from MobileViT stages 2, 3, 4
        self.proj2 = nn.Conv2d(48, out_channels, 1)
        self.proj3 = nn.Conv2d(64, out_channels, 1)
        self.proj4 = nn.Conv2d(80, out_channels, 1)

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, hidden_states):

        f2 = self.proj2(hidden_states[2])
        f3 = self.proj3(hidden_states[3])
        f4 = self.proj4(hidden_states[4])

        # Use Stage 2 spatial resolution
        target_size = f2.shape[-2:]

        f3 = F.interpolate(
            f3,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        f4 = F.interpolate(
            f4,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        combined = torch.cat([f2, f3, f4], dim=1)

        return self.fusion(combined)

class PIIDetectionHead(nn.Module):

    def __init__(self, in_channels=64, num_classes=7):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Conv2d(
                in_channels, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Is a PII region present?
        self.objectness = nn.Conv2d(
            64, 1, kernel_size=1
        )

        # Which PII category?
        self.classifier = nn.Conv2d(
            64, num_classes, kernel_size=1
        )

        # Bounding box coordinates
        self.box_regressor = nn.Conv2d(
            64, 4, kernel_size=1
        )

    def forward(self, features):

        x = self.shared(features)

        objectness_logits = self.objectness(x)
        class_logits = self.classifier(x)
        box_logits = self.box_regressor(x)

        return {
            "objectness_logits": objectness_logits,
            "class_logits": class_logits,
            "box_logits": box_logits
        }

class MobileViTPIIDetector(nn.Module):

    def __init__(
        self,
        backbone,
        fusion_module,
        detection_head
    ):
        super().__init__()

        self.backbone = backbone
        self.fusion = fusion_module
        self.detection_head = detection_head

    def forward(self, pixel_values):

        # Extract intermediate MobileViT features
        backbone_outputs = self.backbone(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True
        )

        # Combine multi-scale features
        fused_features = self.fusion(
            backbone_outputs.hidden_states
        )

        # Predict PII regions
        predictions = self.detection_head(
            fused_features
        )

        return predictions
