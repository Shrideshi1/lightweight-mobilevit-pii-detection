# Historical Research Notebooks

These notebooks document the experimental development of the
Lightweight MobileViT document PII detection project.
They contain original Python code, saved experimental results,
tables, graphs and document visualizations.

## Notebook Index

| Notebook | Research purpose |
|---|---|
| [01_dataset_exploration.ipynb](01_dataset_exploration.ipynb) | Preliminary FUNSD dataset exploration and investigation of document layouts and annotations. |
| [02_synthetic_pii_generation.ipynb](02_synthetic_pii_generation.ipynb) | Synthetic PII generation, document rendering, annotation creation and dataset organization. |
| [03_ocr_ner_baseline.ipynb](03_ocr_ner_baseline.ipynb) | Development and evaluation of the Tesseract OCR, spaCy NER, regex and field-label baseline. |
| [04_lightweight_vit.ipynb](04_lightweight_vit.ipynb) | Initial MobileViT architecture, detection head, loss functions, training and evaluation. |
| [05_mobilevit_improvement.ipynb](05_mobilevit_improvement.ipynb) | Model improvements, diverse document fine-tuning, table-layout experiments, combined training and final model selection. |
| [06_robustness_evaluation.ipynb](06_robustness_evaluation.ipynb) | Earlier robustness experiments, image degradation methods and localization diagnostics. |
| [07_interactive_pii_demo.ipynb](07_interactive_pii_demo.ipynb) | Initial Gradio application development, redaction previews, side-by-side comparison and deployment experiments. |
| [08_final_comparative_evaluation.ipynb](08_final_comparative_evaluation.ipynb) | Final OCR optimization, comparative evaluation, CPU benchmarking, statistical analysis, robustness evaluation, further application improvements and final deployment experiments. |

## Execution Status and Limitations

- These notebooks are historical research records containing original Python code and saved experimental outputs.
- Some cells contain only function definitions, class definitions or configuration settings and therefore have no visible outputs.
- Historical intermediate experiments and most execution errors are retained as part of the research process.
- Some cells contain Google Colab-specific paths and dependencies.
- Historical intermediate checkpoints are not included.
- Historical directory structures may differ from the final repository.
- Notebook-level widget metadata has been removed.
- Larger notebooks may not render completely in GitHub. They can be downloaded and opened in Google Colab or Jupyter Notebook to inspect their saved outputs.
- Rerunning the notebooks is not required to view the saved experimental results.
- The final selected model and synthetic datasets are included separately in the repository.

## Reproducibility

The repository-level execution pipeline provides the supported
method for reproducing final evaluation results and launching
the interactive application.

Refer to the [main project README](../README.md) for installation
instructions, dependencies and execution commands.

## Application Development History

Notebook 07 documents the initial interactive application
and deployment experiments. Notebook 08 contains further
application improvements and deployment changes.

The final supported CPU application is provided in `app/`.
The public Hugging Face Space provides the hosted application.

Two temporary Gradio sharing URLs were removed from the
saved outputs of Notebook 07.

## Preservation Summary

| Item | Count |
|---|---:|
| Historical research notebooks included | 8 |
| Saved experimental output entries preserved | 979 |
| Saved images and visualizations preserved | 83 |

The original research notebooks remain unchanged in the
research workspace.


## Historical Output Cleanup

One obsolete Google Colab Drive mounting error was removed
from the published copy of Notebook 02. All Python code and
successful experimental outputs remain unchanged. The original
research notebook retains the complete execution history.
