# Historical Research Notebooks

These notebooks document the experimental development of the Lightweight MobileViT document PII detection project.

## Notebook index

| Notebook | Research purpose |
|---|---|
| [02_synthetic_pii_generation.ipynb](02_synthetic_pii_generation.ipynb) | Synthetic PII generation, document rendering, annotation creation and dataset organization. |
| [03_ocr_ner_baseline.ipynb](03_ocr_ner_baseline.ipynb) | Development and evaluation of the Tesseract OCR, spaCy NER, regex and field-label baseline. |
| [04_lightweight_vit.ipynb](04_lightweight_vit.ipynb) | Initial MobileViT architecture, detection head, loss functions, training and evaluation. |
| [05_mobilevit_improvement.ipynb](05_mobilevit_improvement.ipynb) | Model improvements, diverse document fine-tuning, table-layout experiments, combined training and final model selection. |
| [06_robustness_evaluation.ipynb](06_robustness_evaluation.ipynb) | Earlier robustness experiments, image degradation methods and localization diagnostics. |
| [08_final_comparative_evaluation.ipynb](08_final_comparative_evaluation.ipynb) | Final OCR optimization, comparative evaluation, CPU benchmarking, statistical analysis and robustness evaluation. |

## Execution status and limitations

- These notebooks are historical research records, not independently executable notebooks.
- Historical Python code is retained in Markdown code blocks to prevent accidental execution.
- Saved outputs and runtime metadata have been removed.
- Credential-related and public-sharing cells were excluded where detected.
- Historical intermediate checkpoints are not included.
- HISTORICAL_PROJECT_ROOT denotes the original experimental workspace.
- Historical directory structures may differ from the final repository.
- The final selected model and synthetic datasets are included separately in the repository.
- The repository-level execution pipeline is intended for reproducing supported final evaluation results.

## Excluded notebooks

- 01_dataset_exploration.ipynb: preliminary FUNSD exploration; not required for the final synthetic dataset evaluation.
- 07_interactive_pii_demo.ipynb: historical application development and deployment; superseded by the final application in app/.

## Preservation summary

- Historical research notebooks included: 6
- Historical code references retained: 428
- Saved output cells removed: 401
- Historical cells excluded during cleanup: 7
- Original research notebooks preserved: 8/8
