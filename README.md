<div align="center">
  <img src="asset/geollama_logo-removebg-preview.png" alt="GeoLlama Logo" height="120">

  # 🌍 GeoLlama

  ### Large Language and Vision Assistant for Earth Observation

  **[Kha Do](https://ikhado.github.io/)**

  [![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
  [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets-orange.svg)](https://huggingface.co/datasets/ikhado/GeoLlama_Instruct)
  [![Conda](https://img.shields.io/badge/Conda-GeoLlama-44A833.svg?style=flat&logo=anaconda)](https://docs.conda.io/)

  *A Visual Large Language Assistant for Multi-spectral Remote Sensing Data*

  [Installation](#-installation) • [Datasets](#-datasets) • [Training](#-training) • [Evaluation](#-evaluation)
</div>

---
# Overview

## Contributions

- **GeoLlama**: Introduced **GeoLlama**, the large Vision-Language Model (VLM) for multi-spectral remote-sensing imagery.
  - Propose a novel **Grounded Spectral-aware Connector (GSC)** module that integrates visible and non-visible spectral bands.
  - Inject spectral knowledge into all cross-attention layers of the language model, enabling the full exploitation of spectral cues and expert knowledge across diverse remote sensing tasks.

- **GeoLlamaInstData**: Constructed **GeoLlamaInstData**, the large-scale instruction-following dataset for multi-spectral imagery.
  - Pair spectral images with rich, object-centric, and deep analysis conversations.
  - Provide rigorous training and benchmarking for VLMs in remote-sensing applications.

- **Experimental Results**: Demonstrated that **GeoLlama**, by effectively leveraging spectral information, outperforms both general-purpose VLMs and specialized remote sensing VLMs.
  - Achieved superior performance in multi-label classification, image description, and visual question answering tasks.


## 📋 Table of Contents

- [🚀 Installation](#-installation)
- [📊 Datasets](#-datasets)
- [🎯 Training](#-training)
- [📈 Evaluation](#-evaluation)
- [🙏 Acknowledgements](#-acknowledgements)

---

##  Installation

> **⚠️ Important:** This project is designed for Linux. For other operating systems, please refer to:
> - [macOS Instructions](https://github.com/haotian-liu/LLaVA/blob/main/docs/macOS.md)
> - [Windows Instructions](https://github.com/haotian-liu/LLaVA/blob/main/docs/Windows.md)

### 1. Clone Repository
```bash
git clone https://github.com/ikhado/GeoLlama.git
cd GeoLlama
```

### 2. Setup Environment
```bash
# Create and activate conda environment
conda create -n GeoLlama python=3.10 -y
conda activate GeoLlama

# Upgrade pip and install package
pip install --upgrade pip
pip install -e .
```

### 3. Install Training Dependencies
```bash
# Install training-specific packages
pip install -e ".[train]"
pip install flash-attn --no-build-isolation
```

###  Updating to Latest Version
```bash
git pull
pip install -e .
```

---

## 📊 Datasets

### 🌐 Primary Dataset
Download the image-caption pairs from **[ChatEarthNet](https://zenodo.org/records/11003436)**.

Data construction process:

![Data Construction Process](asset/data_construction.png)

### 📁 Available JSON Files

| Dataset Type | File | Description |
|--------------|------|-------------|
| **Pre-training** | [`GeoLlama_Pre_train.json`](https://huggingface.co/datasets/ikhado/GeoLlama_Instruct/blob/main/GeoLlama_Pre_train.json) | Initial training dataset |
| **Instruction Tuning** | [`GeoLlama_Instruct.json`](https://huggingface.co/datasets/ikhado/GeoLlama_Instruct/blob/main/GeoLlama_Instruct.json) | Fine-tuning dataset |

---

## 🎯 Training

Model architecture:

![GeoLlama Model Architecture](asset/geollama_model.png)

We utilize the pre-trained backbone **[Llama-3.2-11B-Vision-Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct)** and train the projector from scratch.

###  Training Scripts

| Training Phase | Script | Dataset |
|----------------|--------|---------|
| **Pre-training** | [`pre_train_llama32.sh`](/scripts/pre_train_llama32.sh) | Pre-training dataset |
| **Visual Instruction Tuning** | [`fine_tune_llama32.sh`](/scripts/fine_tune_llama32.sh) | Instruction fine-tuning dataset |

---

## 📈 Evaluation

For evaluation procedures, refer to the evaluation script:
```bash
./geollama/eval/test.py
```

Visualization Results:

![Example Results](./asset/Examples.png)

---

##  Acknowledgements

We gratefully acknowledge the following projects upon which our work is built:

<div align="center">

[![GeoChat](https://img.shields.io/badge/GeoChat-Repository-1f77b4.svg?style=for-the-badge)](https://github.com/mbzuai-oryx/geochat)
[![Llama3.2 Vision](https://img.shields.io/badge/Llama3.2--Vision-Finetune-ff7f0e.svg?style=for-the-badge)](https://github.com/2U1/Llama3.2-Vision-Finetune)

</div>

---

<div align="center">

**Made with ❤️ for the Remote Sensing Community**

[![GitHub Stars](https://img.shields.io/github/stars/ikhado/GeoLlama?style=social)](https://github.com/ikhado/GeoLlama)
[![GitHub Forks](https://img.shields.io/github/forks/ikhado/GeoLlama?style=social)](https://github.com/ikhado/GeoLlama)

</div>
