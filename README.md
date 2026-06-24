# Multi-Modal Speaker Classification in Educational Settings



> 📄 **Paper:** *Under Construction*



---

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Requirement](#requirements)
- [Environment Setup](#environment-setup)
- [Checkpoints](#checkpoints)
- [Running Model (no SLURM)](#running-model-no-slurm)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Citation](#citation)

---

## Overview



---

## Installation

---

### Requirements

- Python 3.8+
- PyTorch ≥ 1.13 with CUDA
- Conda (recommended)

---
### Environment Setup

```bash
git clone <repo-url>
cd Speaker-Classification-MultiModal-Approach
conda create -n env --file requirements.txt python=3.83.13.12 -y
conda activate env

```
---



---

## Checkpoints
**Under Construction**
---





---

## Running Model (no SLURM)

For running and testing the model, make sure to update the fields within the config.json file and the shell script to mirror the workspace:

```bash
sh ./finetuning.sh
```

---

## Results

| Modality | F-1 Score | Precision | Accuracy | Recall |
|:---|:---:|:---:|:---:|:---:|
| Text Only | 0.79 | 0.81 | 0.79 | 0.77 |
| Audio Only | 0.62 | 0.67 | 0.66 | 0.59 |
| **Text + Audio** | **0.82** | **0.82** | **0.83** | **0.82** |
The \textbf{} bold formatting is converted to Markdown **bold**, and the LaTeX column definitions/borders are replaced with standard Markdown table syntax. Note that Jupyter Markdown doesn't support the \label{} reference, so that's dropped.

---

## Repository Structure

All of the source code is located within the src directory while all of the information pertaining to scripts is within the scripts directory.

---

## Citation

> **Under Construction** — citation will be added upon paper publication.

```bibtex
@article{,
  title   = {},
  author  = {},
  journal = {},
  year    = {}
}
```
