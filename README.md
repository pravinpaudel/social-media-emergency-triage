# Social Media Emergency Triage

A multimodal disaster-response project using the CrisisMMD dataset to triage social media posts for humanitarian relevance and disaster intelligence.

This repository contains exploratory analysis, preprocessing, and modeling work in a notebook that combines:
- Text signals from tweets
- Image signals from attached media
- Human-annotated crisis labels

## Repository Contents

- `Model_DS.ipynb`: End-to-end notebook for preprocessing, exploratory analysis, baseline modeling, and multimodal model training.
- `Project_Report.pdf`: Project report and findings.
- `Presentation.pdf`: Slide deck summary.
- `LICENSE`: License file.

## Problem Context

During disasters, responders face high-volume social media streams. This project focuses on triaging multimodal posts to identify useful information quickly.

The notebook references the **CrisisMMD** dataset, which includes event-based tweet and image pairs from major natural disasters with labels for:
- Informativeness (informative vs non-informative)
- Humanitarian categories (for example: affected individuals, rescue efforts, infrastructure damage)
- Image damage severity (severe, mild, little/no damage)

## Workflow Implemented

The notebook is organized in two main parts:

1. Preprocessing and exploration
- Load and combine event-level TSV annotation files
- Inspect data quality (missing values, duplicates, data types)
- Explore class distributions and confidence scores
- Prepare label encoding and cleaned training data

2. Modeling
- Build a text baseline using TF-IDF + Logistic Regression
- Build a multimodal model using CLIP text/image representations with a PyTorch classifier
- Use event-based train/validation/test split for better real-world generalization
- Evaluate with macro F1 and detailed classification report

## Dataset

The project expects CrisisMMD annotation files and image data (original notebook setup uses Google Drive paths).

If you run locally, update the path variables in the notebook to your local dataset directory.

## Requirements

The notebook imports these core packages:
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- torch
- transformers
- Pillow

Optional/runtime-specific:
- google-colab (only needed if running in Google Colab and mounting Drive)

## Quick Start

1. Clone the repository.
2. Create and activate a Python 3.10+ environment.
3. Install dependencies.
4. Open and run `Model_DS.ipynb`.
5. Update dataset paths in the notebook before execution.

Example dependency install:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn torch transformers pillow jupyter
```

## Notes

- Several cells are designed for Colab (`drive.mount(...)`). Remove or adapt those cells for local execution.
- Model checkpoint saving is handled inside the notebook (for example, best multimodal classifier state).

## Evaluation Focus

The notebook reports performance with:
- Macro F1-score (for class-imbalance-aware evaluation)
- Per-class precision/recall/F1 via classification report
- Confusion matrix for error analysis

## Future Improvements

- Add a standalone training script outside notebook form
- Add reproducible environment files (`requirements.txt` or `environment.yml`)
- Add automated experiment tracking and model versioning
- Add inference pipeline for real-time triage
