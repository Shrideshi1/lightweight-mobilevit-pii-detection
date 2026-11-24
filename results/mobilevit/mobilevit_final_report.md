# Final MobileViT PII Detection Report

Generated: 2026-11-24T01:10:24.878618+00:00

## 1. Research objective

Develop a lightweight image-based PII detector and improve its performance across multiple synthetic document layouts.

## 2. Model architecture

- Backbone: apple/mobilevit-xx-small
- Parameters: 1,112,124
- Model size: 4.38 MB
- Input resolution: 512 x 512
- Detection grid: 64 x 64
- PII classes: PERSON, EMAIL, PHONE, ADDRESS, DOB, ID_NUMBER, ACCOUNT_NUMBER
- Selected fine-tuning epoch: 4

## 3. Dataset summary

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| Original | 300 | 60 | 60 |
| Diverse | 450 | 75 | 75 |
| Table | 300 | 60 | 60 |
| Total | 1050 | 195 | 195 |

- Total documents: 1,440
- Training PII regions: 7,718
- Validation PII regions: 1,422
- Test PII regions: 1,455
- Total annotated PII regions: 10,595
- Missing images: 0
- Invalid annotation entries detected: 0
- Exact cross-split image duplicates detected: 0

## 4. Combined-layout fine-tuning

| Epoch | Original F1 | Diverse F1 | Table F1 | Combined Micro F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.7020 | 0.8316 | 0.5935 | 0.7104 |
| 2 | 0.7277 | 0.8415 | 0.7070 | 0.7600 |
| 3 | 0.7569 | 0.8755 | 0.7635 | 0.8016 |
| 4 | 0.7592 | 0.8907 | 0.7438 | 0.7985 |

All epoch comparisons above use a confidence threshold of 0.75.

## 5. Selected operating configurations

| Configuration | Threshold | Selection criterion |
|---|---:|---|
| Primary | 0.80 | Maximum validation micro F1 |
| Privacy-focused | 0.75 | Maximum validation F2 |

Both configurations use the same Epoch 4 model.

## 6. Final test performance

| Configuration | Dataset | Precision | Recall | F1 | F2 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | Original | 0.7197 | 0.9413 | 0.8158 | 0.8867 | 321 | 125 | 20 |
| Primary | Diverse | 0.9074 | 0.9524 | 0.9294 | 0.9430 | 500 | 51 | 25 |
| Primary | Table | 0.7233 | 0.8166 | 0.7671 | 0.7961 | 481 | 184 | 108 |
| Primary | Combined | 0.7834 | 0.8948 | 0.8354 | 0.8701 | 1302 | 360 | 153 |
| Privacy-focused | Original | 0.6646 | 0.9589 | 0.7851 | 0.8809 | 327 | 165 | 14 |
| Privacy-focused | Diverse | 0.8288 | 0.9771 | 0.8969 | 0.9434 | 513 | 106 | 12 |
| Privacy-focused | Table | 0.6614 | 0.8557 | 0.7461 | 0.8082 | 504 | 258 | 85 |
| Privacy-focused | Combined | 0.7176 | 0.9237 | 0.8077 | 0.8735 | 1344 | 529 | 111 |

## 7. Localization error analysis

| Dataset | Evaluation | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Original | Class-aware | 0.7197 | 0.9413 | 0.8158 |
| Original | Class-agnostic | 0.7242 | 0.9472 | 0.8208 |
| Diverse | Class-aware | 0.9074 | 0.9524 | 0.9294 |
| Diverse | Class-agnostic | 0.9129 | 0.9581 | 0.9349 |
| Table | Class-aware | 0.7233 | 0.8166 | 0.7671 |
| Table | Class-agnostic | 0.7278 | 0.8217 | 0.7719 |
| Combined | Class-aware | 0.7834 | 0.8948 | 0.8354 |
| Combined | Class-agnostic | 0.7882 | 0.9003 | 0.8406 |

## 8. Per-class performance

| PII class | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| ID_NUMBER | 0.9567 | 0.9522 | 0.9544 | 199 | 9 | 10 |
| PHONE | 0.9296 | 0.9384 | 0.9340 | 198 | 15 | 13 |
| ADDRESS | 0.8436 | 0.9318 | 0.8855 | 205 | 38 | 15 |
| ACCOUNT_NUMBER | 0.7581 | 0.9307 | 0.8356 | 188 | 60 | 14 |
| EMAIL | 0.8218 | 0.8218 | 0.8218 | 166 | 36 | 36 |
| DOB | 0.6471 | 0.9212 | 0.7602 | 187 | 102 | 16 |
| PERSON | 0.6139 | 0.7644 | 0.6809 | 159 | 100 | 49 |

## 9. Key findings

- Combined-layout fine-tuning substantially improved table-layout detection.
- The primary configuration achieved a combined test micro F1 of 0.8354.
- The privacy-focused configuration achieved a combined test recall of 0.9237.
- Class-agnostic evaluation provided only a small improvement over class-aware evaluation.
- PERSON and EMAIL contributed the largest numbers of false negatives.
- PERSON and DOB contributed the largest numbers of false positives.
- Visual inspection showed substantially improved table-layout bounding box localization, although missed regions and duplicate predictions remain.

## 10. Limitations

- Evaluation uses synthetic documents.
- Real-world document generalization is unverified.
- Exact duplicate checking does not exclude near-duplicates or shared templates.
- Original and diverse test sets were also used in earlier experimental evaluations.
- Dense table layouts remain challenging.
- IoU-based detection accuracy does not guarantee complete sensitive-text coverage for redaction.
- Post-test diagnostic findings must not be used for further optimization without a fresh test set for independent final evaluation.

## 11. Next research phase

Compare MobileViT against OCR+NER using the same 195 test documents, consistent PII categories, matching criteria and evaluation metrics.

The comparison should also measure inference latency, memory consumption and deployment size.

## 12. Saved artifacts

- Final model: `app/mobilevit_pii_final.pth`
- Model configuration: `app/model_config.json`
- Test metrics JSON: `results/mobilevit/final_test_metrics.json`
- Test metrics CSV: `results/mobilevit/final_test_metrics.csv`
- Error analysis: `results/mobilevit/localization_error_analysis.json`
- Visualizations: `results/mobilevit/visual_verification`
