# Lightweight MobileViT vs OCR+NER for Document PII Detection

## Project Overview

The main objective of this project is to investigate whether a
lightweight deep learning model can detect personally identifiable
information (PII) in document images more efficiently than a
traditional OCR-based approach.

Traditional approaches extract text using Optical Character
Recognition (OCR) and identify sensitive information using Named
Entity Recognition (NER) and rule-based methods.

In this project, I developed a MobileViT-based model to detect
and localize PII directly from document images without performing OCR.

I compared both approaches based on detection accuracy, CPU
inference time, privacy-related performance, and robustness.

## Live Interactive Demo

**[Launch the Document PII Detection Application](https://huggingface.co/spaces/shrideshi/document-pii-detection)**

The interactive application is publicly available on Hugging Face Spaces.
No local installation is required to use the online demo.

The application supports:

- Single-model analysis and side-by-side comparison
- Balanced Detection and High Recall configurations
- Optimized OCR+NER detection
- Built-in sample documents and document uploads
- PII bounding boxes and detection tables
- Redaction previews and processing time comparison

The hosted application uses Hugging Face ZeroGPU for MobileViT
inference and CPU-based inference for OCR+NER.

The experimental results reported in this project were obtained
using the original CPU implementation. Online processing times
may include GPU allocation overhead and are not directly
comparable to the controlled CPU benchmark.

**Privacy notice:** This application is a research prototype.
Use only synthetic or non-sensitive documents. Complete PII
detection and redaction are not guaranteed.

## Cost and Execution Options

The entire project can be run locally on a CPU without paid APIs, cloud subscriptions, or GPU hardware. Both MobileViT and OCR+NER support end-to-end document PII detection and redaction using open-source models and libraries.

| Execution option | Cost | Hardware |
|---|---|---|
| Local application | Free | CPU |
| Local evaluation | Free | CPU |
| Hugging Face live demo | Free within available usage quotas | ZeroGPU for MobileViT; CPU for OCR+NER |

To run the free local version, follow the Quick Start instructions and execute `python run.py --mode demo`.

Alternatively, use the hosted Hugging Face demo through the link above. No paid API keys or subscriptions are required for the local version.

The hosted application is optional and subject to Hugging Face resource availability and usage limits. Users may need to sign in with a free Hugging Face account if the anonymous guest quota is exhausted. The local CPU version remains fully functional independently of the hosted service.

## Quick Start

The final trained model and test datasets are included
in this repository. Retraining and GPU access are not
required to run the application or reproduce the final
accuracy results.

### 1. Download the Project

~~~bash
git clone https://github.com/Shrideshi1/lightweight-mobilevit-pii-detection.git
cd lightweight-mobilevit-pii-detection
~~~

If the repository is private, GitHub access is required.
Alternatively, download and extract the repository ZIP file.

### 2. Install Dependencies

Open a terminal or command prompt in the project root directory
(the directory containing `run.py` and `requirements.txt`).

Complete the following steps in order.

#### 2.1 Install Tesseract OCR

Tesseract OCR is a system-level dependency that must be installed
separately from the Python packages. Installing `pytesseract`
through pip does not install the Tesseract OCR engine.

**Windows (PowerShell):**

Install Tesseract using Windows Package Manager:

~~~powershell
winget install --id UB-Mannheim.TesseractOCR --exact
~~~

Keep English language support selected and use the default
installation directory:

~~~text
C:\Program Files\Tesseract-OCR
~~~

If `winget` is unavailable, download the Windows installer from
the [UB Mannheim Tesseract distribution page](https://github.com/UB-Mannheim/tesseract/wiki).

Add Tesseract to the PATH for the current PowerShell session:

~~~powershell
$env:Path += ";C:\Program Files\Tesseract-OCR"
~~~

If using Windows Command Prompt instead of PowerShell:

~~~bat
set "PATH=%PATH%;C:\Program Files\Tesseract-OCR"
~~~

These PATH changes apply only to the current terminal session. Repeat the appropriate PATH command whenever you open a new terminal, unless Tesseract has been added permanently to your PATH.
To make the configuration permanent, add
`C:\Program Files\Tesseract-OCR` to your Windows user PATH
through Environment Variables and reopen the terminal.

If Tesseract was installed in a different directory, use that
directory instead.

**Ubuntu/Debian Linux:**

~~~bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
~~~

**macOS (using Homebrew):**

~~~bash
brew install tesseract
~~~

**Verify the installation (all platforms):**

~~~bash
tesseract --version
tesseract --list-langs
~~~

Ensure that the Tesseract version is displayed and `eng` is
included in the available languages before continuing.

#### 2.2 Create a Python Virtual Environment

Use Python 3.12 or 3.13.

~~~bash
python -m venv .venv
~~~

#### 2.3 Activate the Virtual Environment

Windows (Command Prompt):

~~~bat
.venv\Scripts\activate.bat
~~~

Windows (PowerShell):

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Linux/macOS:

~~~bash
source .venv/bin/activate
~~~

After activation, the terminal prompt should begin with `(.venv)`.

Verify that Python and pip are available:

~~~bash
python --version
python -m pip --version
~~~

If Python reports `No module named pip`, ensure that the virtual
environment is activated and run:

~~~bash
python -m ensurepip --upgrade
python -m pip --version
~~~

Complete these checks before installing the dependencies.

#### 2.4 Install PyTorch

Install CPU-only PyTorch:

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3.0"
~~~

#### 2.5 Install All Remaining Dependencies

~~~bash
python -m pip install -r requirements.txt
~~~

**This step is mandatory.** Installing PyTorch alone is not
sufficient to run the application.

#### 2.6 Verify the Installation

~~~bash
python -m pip check
~~~

The expected output is:

~~~text
No broken requirements found.
~~~

Ensure all installation commands complete successfully before
proceeding to Step 3.

Before running the project in a new terminal, activate the
virtual environment again and verify that Tesseract is available
using `tesseract --version`. If necessary, repeat the PATH
configuration in Step 2.1.

### 3. Launch the Interactive Application

~~~bash
python run.py --mode demo
~~~

Open the local URL displayed in the terminal,
typically http://127.0.0.1:7860, in a web browser.

The application includes sample documents for testing.
Users can compare MobileViT and OCR-based detection,
view bounding boxes, preview redaction, and compare
inference times.

Use only synthetic or non-sensitive documents.

### 4. Reproduce the Evaluation Results

| Task | Command |
|---|---|
| Quick evaluation | `python run.py --mode evaluate --limit-per-dataset 1` |
| Full accuracy evaluation | `python run.py --mode evaluate` |
| Generate tables and figures | `python run.py --mode results` |

The quick evaluation processes three documents using
all four model configurations.

The full accuracy evaluation processes 195 test
documents with 780 inference executions. It took
approximately 11 minutes in the verification CPU
environment. Actual execution time may vary.

Evaluation outputs are saved in:

- `generated_results/accuracy/`

Generated tables and figures are saved in:

- `generated_results/figures/`

The results mode uses recorded experimental results.
It does not rerun the CPU benchmark, robustness
experiments, or statistical bootstrap analysis.

For more details, see
[Running the Project](#running-the-project).

## Dataset

I generated three synthetic document datasets with different
document layouts.

| Dataset | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Original | 300 | 60 | 60 | 420 |
| Diverse | 450 | 75 | 75 | 600 |
| Table | 300 | 60 | 60 | 420 |
| Total | 1050 | 195 | 195 | 1440 |

The datasets contain 10,595 annotated PII regions, including
1,455 regions in the final test datasets.

The following seven PII categories are supported:

- PERSON
- EMAIL
- PHONE
- ADDRESS
- DOB
- ID_NUMBER
- ACCOUNT_NUMBER

## Methodology

### OCR+NER Approach

The OCR-based approach uses:

- Tesseract OCR for text extraction.
- spaCy for named entity recognition.
- Regular expressions for structured PII categories.
- Field-label rules for additional PII detection.

The original configuration used Tesseract page segmentation
mode 6 (PSM 6). During validation, I identified text extraction
issues with certain document layouts.

After evaluating alternative configurations, I selected
PSM 11 as the optimized OCR configuration.

### MobileViT Approach

The deep learning model uses a pretrained MobileViT-XXS
backbone with a custom multi-scale feature fusion module
and a PII detection head.

The model predicts object confidence, PII category, and
bounding box coordinates.

- Model parameters: 1,112,124
- Input image size: 512 x 512
- Primary confidence threshold: 0.80
- Privacy confidence threshold: 0.75
- NMS IoU threshold: 0.50

I initially trained the model using the original dataset
and gradually introduced more diverse document layouts.

Training only on table documents reduced performance on
previously learned layouts. Therefore, I used combined
layout fine-tuning to improve performance across all three
datasets.

Both final MobileViT configurations use the same trained
model with different confidence thresholds selected using
validation data.

## Evaluation

The final evaluation was performed using 195 test documents
containing 1,455 annotated PII regions.

A prediction was considered correct when the predicted
category matched the ground truth category and the
Intersection over Union (IoU) was at least 0.50.

One-to-one matching was used between predicted and ground
truth regions.

### Detection Accuracy

| Configuration | Precision | Recall | F1 | F2 | False Negatives |
|---|---:|---:|---:|---:|---:|
| MobileViT Primary | 0.7834 | 0.8948 | 0.8354 | 0.8701 | 153 |
| MobileViT Privacy | 0.7176 | 0.9237 | 0.8077 | 0.8735 | 111 |
| OCR Original | 0.6933 | 0.7347 | 0.7134 | 0.7260 | 386 |
| OCR Optimized | 0.7659 | 0.8632 | 0.8116 | 0.8418 | 199 |

![Detection accuracy](results/accuracy_comparison/combined_detection_metrics.png)

The MobileViT Primary configuration achieved the highest
overall F1 score.

The MobileViT Privacy configuration achieved the highest
recall and F2 score. It reduced missed PII regions by
approximately 44.2% compared with optimized OCR.

However, the higher recall also resulted in more false
positive detections.

### CPU Performance

| Configuration | Mean Latency (ms) |
|---|---:|
| MobileViT Primary | 384.05 |
| MobileViT Privacy | 382.93 |
| OCR Original | 598.81 |
| OCR Optimized | 703.49 |

![CPU performance](results/cpu_benchmark/cpu_latency_comparison.png)

Both MobileViT configurations reduced mean CPU inference
latency by approximately 45% compared with optimized OCR.

The benchmark used single-threaded CPU execution.
Model loading, disk access, and visualization were excluded
from the measured inference time.

These results are specific to the experimental environment.

### Statistical Analysis

I used paired bootstrap resampling with 10,000 iterations
to estimate 95% confidence intervals.

The results supported improvements in recall and CPU
inference time for both MobileViT configurations compared
with optimized OCR.

The MobileViT Primary configuration also showed an
improvement in F1 score. However, the F1 difference between
MobileViT Privacy and optimized OCR was inconclusive.

The confidence intervals were not adjusted for multiple
comparisons.

### Robustness Evaluation

| Condition | MobileViT Primary F1 | MobileViT Privacy F1 | Optimized OCR F1 |
|---|---:|---:|---:|
| Clean | 0.8354 | 0.8077 | 0.8116 |
| Gaussian Blur | 0.7495 | 0.7271 | 0.5748 |
| Gaussian Noise | 0.5711 | 0.5713 | 0.7698 |
| Reduced Contrast | 0.5665 | 0.5860 | 0.8105 |

![Robustness evaluation](results/robustness/analysis/robustness_f1_comparison.png)

MobileViT performed better under Gaussian blur, while
optimized OCR performed better under Gaussian noise
and reduced contrast.

This shows that neither approach performs better under
every image condition.

## Installation

### Requirements

- Python 3.12 or 3.13
- Tesseract OCR with English language support
- Internet access for initial setup
- CPU execution is supported without a GPU

### Step 1: Install Tesseract

For Ubuntu:

~~~bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
~~~

For other operating systems, install Tesseract separately
and make sure it is available in the system PATH.

### Step 2: Create a Python Environment

~~~bash
python -m venv .venv
~~~

Activate on Linux or macOS:

~~~bash
source .venv/bin/activate
~~~

Activate on Windows (PowerShell):

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Activate on Windows (Command Prompt):

~~~bat
.venv\Scripts\activate.bat
~~~

Follow the Python, pip, and Tesseract verification instructions
in the Quick Start section before installing dependencies.

If venv is unavailable, virtualenv can be used instead.

### Step 3: Install Dependencies

Install CPU PyTorch:

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3.0"
~~~

Install the remaining dependencies:

~~~bash
python -m pip install -r requirements.txt
python -m pip check
~~~

## Running the Project

The run.py file is the main entry point.

### Interactive Application

~~~bash
python run.py --mode demo
~~~

The application allows users to upload document images,
select sample documents, compare detection results,
preview redaction, and compare inference times.

Only synthetic or non-sensitive documents should be used.

### Quick Evaluation

~~~bash
python run.py --mode evaluate --limit-per-dataset 1
~~~

This evaluates one document from each dataset using all
four configurations.

### Full Accuracy Evaluation

~~~bash
python run.py --mode evaluate
~~~

This evaluates all 195 test documents using four
configurations, resulting in 780 inference executions.

The full evaluation took approximately 11 minutes in
the verification CPU environment.

Results are saved under generated_results/accuracy/.

### Generate Tables and Figures

~~~bash
python run.py --mode results
~~~

This command generates key accuracy tables and figures
from recorded detection counts and exports the saved
benchmark, statistical, and robustness results.

Results are saved under generated_results/figures/.

This command does not rerun model inference, CPU benchmarks,
bootstrap experiments, or robustness experiments.

The original experimental results are not overwritten.

## Repository Structure

~~~text
lightweight-mobilevit-pii-detection/
|-- app/
|   |-- app.py
|   |-- mobilevit_model.py
|   |-- mobilevit_inference.py
|   |-- mobilevit_pii_final.pth
|   |-- model_config.json
|   |-- ocr_ner_optimized.py
|   |-- samples/
|-- data/
|   |-- synthetic_pii/
|   |-- synthetic_pii_diverse/
|   |-- synthetic_pii_table/
|-- scripts/
|   |-- common.py
|   |-- model_inference.py
|   |-- ocr_ner_baseline.py
|   |-- evaluate.py
|   |-- generate_results.py
|-- results/
|-- notebooks/
|-- docs/
|-- run.py
|-- requirements.txt
|-- packages.txt
|-- environment_reference.json
|-- README.md
~~~

The notebooks directory contains eight historical research
notebooks with original code and saved experimental outputs.
They document the development process and may require
environment-specific setup to rerun. Use the supported `run.py`
entry point for reproducible application and evaluation execution.

The final trained model is included in the repository.
Retraining is not required for the final accuracy evaluation.

## Reproducibility

I independently executed the full accuracy evaluation
using the packaged project.

All four configurations reproduced the original true
positive, false positive, and false negative counts exactly.

I also created an isolated Python environment and installed
the required Python dependencies from scratch.

The following checks passed:

- Dependency installation and compatibility.
- CPU inference using all four configurations.
- Result generation.
- Final model checksum verification.

The isolated Python environment reused the existing
Colab system installation of Tesseract.

Verification reports are available in docs/verification/.

The source_checkpoint and test_evaluation_completed fields
in model_config.json preserve historical model selection
metadata. The source checkpoint is not required for
inference. Completed test evaluation is documented in
the separate evaluation and verification reports.

### Clean-Environment Application Verification

The local CPU application was also tested in a newly created
isolated Python environment using the main entry point:

~~~bash
python run.py --mode demo
~~~

The application started successfully, and both MobileViT and
OCR+NER completed end-to-end document processing, including
detection tables and redaction previews.

The test used Python 3.13 on Google Colab with CPU-only PyTorch
and the existing system installation of Tesseract.

#### Google Colab Troubleshooting

If the default virtual environment creation fails, use virtualenv.

If application startup fails because of the inherited Colab
Matplotlib backend, set the following environment variable
before launching the application:

~~~bash
export MPLBACKEND=Agg
~~~

The application backend was verified successfully. Image rendering
through the Colab browser proxy was not fully verified.
The local CPU application was also successfully tested on Windows using Python 3.12, an isolated virtual environment, CPU-only PyTorch, and Tesseract OCR. Both MobileViT configurations, OCR+NER, side-by-side comparison, detection tables, and redaction previews were verified through the browser. macOS was not independently tested.

#### Fresh GitHub Clone Verification on Windows

I cloned the GitHub repository into a new directory on Windows
and created a fresh Python 3.12 virtual environment.

The following execution modes were successfully tested:

~~~bash
python run.py --mode demo
python run.py --mode evaluate --limit-per-dataset 1
python run.py --mode results
~~~

The quick evaluation used three test documents and all four
model configurations.

The installation instructions were refined based on the Python
environment and Tesseract PATH issues encountered during testing.
No changes to the trained model or inference implementation
were required.

The full numerical accuracy evaluation was previously reproduced
in the CPU verification environment and was not repeated on Windows.

## Limitations

- The datasets are synthetic and may not represent all
  real-world document variations.
- Earlier model development included evaluation on some
  of the same held-out test datasets.
- MobileViT performance decreased under Gaussian noise
  and reduced contrast.
- Only seven PII categories are supported.
- CPU benchmarking was performed in one hardware environment.
- Robustness testing used limited degradation types and
  severity levels.
- Correct detection based on IoU does not guarantee
  complete redaction of sensitive information.
- The application is a research prototype and is not
  intended for production use.

## Future Work

- Evaluate the model using real-world annotated documents.
- Improve robustness using image degradation augmentation.
- Support additional PII categories.
- Investigate a hybrid MobileViT and OCR-based approach.
- Improve bounding box localization and redaction reliability.
- Evaluate performance on different CPU and GPU environments.

## Conclusion

Through this project, I investigated the possibility of
using a lightweight deep learning model as an alternative
to traditional OCR-based PII detection.

The results show that MobileViT can achieve competitive
detection accuracy while reducing CPU inference time.

The privacy-focused configuration reduced missed PII
regions, although it produced more false positive detections.

The robustness evaluation showed that the performance of
both approaches depends on document quality and layout.

Based on these findings, a hybrid approach combining
MobileViT and OCR could be a useful direction for future work.

## References

- MobileViT: https://arxiv.org/abs/2110.02178
- MobileViT-XXS: https://huggingface.co/apple/mobilevit-xx-small
- PyTorch: https://pytorch.org/
- Transformers: https://huggingface.co/docs/transformers/
- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- spaCy: https://spacy.io/
- Gradio: https://www.gradio.app/

---

Developed as part of the DATA 785 Deep Learning course
at the University of North Carolina at Chapel Hill.

## Historical Research Notebooks

The `notebooks/` directory contains eight historical research
notebooks with their original code and saved experimental
outputs, including tables, graphs, and document visualizations.

These notebooks document the research and development process.
They may contain Google Colab-specific paths, intermediate
experiments, and historical execution errors.

For reproducible execution, use the installation instructions
and the `run.py` entry point described above.

Larger notebooks may not render completely in GitHub's browser
preview. Download and open them in Google Colab or Jupyter
Notebook to inspect their saved outputs. Rerunning the
experiments is not required to view those outputs.


Notebook 07 documents the initial interactive application
and deployment experiments. Notebook 08 documents further
application improvements alongside the final comparative
evaluation. The final supported application is provided in `app/`.

One obsolete Google Colab Drive mounting error was removed from
the published copy of Notebook 02. Two temporary Gradio URLs
were removed from Notebook 07. The original research notebooks
remain unchanged.
