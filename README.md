# WiTraPresGAN - TimeGAN for Data-Driven AI in High-Dimensional Industrial Data

[![Paper](https://img.shields.io/badge/Springer-Publication-blue.svg)](https://link.springer.com/chapter/10.1007/978-981-99-9521-9_36)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7.0-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the implementation code for the scientific paper: **TimeGAN for Data-Driven AI in high dimensional Industrial Data**

**Based on:** PyTorch implementation of TimeGAN (Yoon et al., NeurIPS 2019)  
**Original fork:** https://github.com/birdx0810/timegan-pytorch

## Abstract

The availability of historical process data in predictive maintenance is often insufficient to train complex machine learning models. To address this issue, techniques for data augmentation and synthesis have been developed, including the use of Generative Adversarial Networks (GANs). In this paper, the authors apply the GAN-based approach to synthesize simulated time series data. Experiments are carried out to find a trade-off between the amount of labeled data needed and the accuracy of the synthetic data for downstream tasks. The authors find that using **40% of the original data** for training the GAN results in synthetic data that contains the same information for downstream tasks as the original data, leading to an **estimated speedup of ~60%** in the initial computing time. The results of the evaluation for the authors' own FEM simulation data, as well as for the Tennessee-Eastman benchmark dataset, are presented, demonstrating the potential of GANs in reducing time and energy in process development, while additionally interpolating a fixed parameter grid that is used for simulation purposes.

**Full text:** https://link.springer.com/chapter/10.1007/978-981-99-9521-9_36

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Key Features](#key-features)
- [Datasets](#datasets)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Training TimeGAN](#training-timegan)
  - [Running Experiments](#running-experiments)
  - [Visualization](#visualization)
- [Experiment Scripts](#experiment-scripts)
- [Metrics](#metrics)
- [Results](#results)
- [Citation](#citation)
- [References](#references)
- [License](#license)

## Overview

This repository implements **TimeGAN** (Time-series Generative Adversarial Network) for synthetic time-series generation in industrial processes. The primary goal is to reduce the computational burden of generating large-scale simulation data while maintaining the quality and information content necessary for downstream machine learning tasks.

### TimeGAN Architecture

TimeGAN combines:
- **Adversarial training** for realistic time-series generation
- **Supervised learning** for stepwise conditional distribution
- **Embedding network** for latent space representation
- **Recovery network** for reconstruction

This enables the generation of high-quality synthetic time-series data that preserves:
- Temporal dynamics
- Cross-feature correlations
- Statistical properties of the original data

## Repository Structure

```
WiTraPresGAN/
├── models/
│   ├── timegan.py              # TimeGAN model implementation
│   ├── utils.py                # Training and generation utilities
│   └── dataset.py              # Dataset handling
├── metrics/
│   ├── metric_utils.py         # Evaluation metrics
│   ├── visualization.py        # Visualization tools
│   └── general_rnn.py          # RNN-based evaluation models
├── data/
│   ├── data_preprocess.py      # Data preprocessing utilities
│   ├── FEM_merged.csv          # FEM simulation dataset
│   └── stock.csv               # Additional dataset
├── notebooks/
│   ├── TSGAN_Example.ipynb     # Example usage notebook
│   └── visualization.ipynb     # Visualization examples
├── output/                      # Generated outputs and models
├── tensorboard/                 # TensorBoard logs
├── run_*.sh                     # Experiment shell scripts
├── main.py                      # Main training script (FEM data)
├── main_TE.py                   # Main training script (Tennessee-Eastman)
├── requirements.txt             # Python dependencies
├── environment.yml              # Conda environment
└── README.md                    # This file
```

## Key Features

✨ **Efficient Data Generation**: Reduce simulation time by ~60% using only 40% of original data  
🔄 **Time-Series Synthesis**: Generate realistic industrial process time-series data  
📊 **Multiple Datasets**: Tested on FEM simulations and Tennessee-Eastman benchmark  
📈 **Comprehensive Metrics**: Feature prediction, one-step-ahead prediction, and re-identification scores  
🎨 **Visualization Tools**: PCA, t-SNE, and time-series plots for quality assessment  
⚡ **GPU Acceleration**: CUDA support for faster training

## Datasets

### 1. FEM Simulation Data
- **Source**: Coupled Finite-Element-Method simulations
- **Description**: High-dimensional time-series from metal forming processes
- **Features**: Temperature, pressure, and process parameters
- **Format**: `data/FEM_merged.csv`

### 2. Tennessee-Eastman Process
- **Source**: Standard benchmark for fault detection
- **Description**: Chemical process simulation data
- **Features**: Multi-variate time-series with normal and fault conditions
- **Format**: Preprocessed CSV format

## Prerequisites

- **Python 3.7+**
- **PyTorch 1.7.0+**
- **CUDA** (optional, for GPU acceleration)
- Additional dependencies (see `requirements.txt`)

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/DataScienceLabFHSWF/WiTraPresGAN.git
   cd WiTraPresGAN
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or using conda:
   ```bash
   conda env create -f environment.yml
   conda activate timegan
   ```

## Usage

### Training TimeGAN

#### For FEM Simulation Data

```bash
python main.py \
    --device cuda \
    --exp FEM_experiment \
    --epochs 1000 \
    --batch_size 128 \
    --max_seq_len 100 \
    --data_fraction 0.4
```

#### For Tennessee-Eastman Data

```bash
python main_TE.py \
    --device cuda \
    --exp TE_experiment \
    --epochs 1000 \
    --batch_size 128 \
    --data_fraction 0.4
```

### Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--device` | Device to use (`cuda` or `cpu`) | `cpu` |
| `--exp` | Experiment name | Required |
| `--epochs` | Number of training epochs | `1000` |
| `--batch_size` | Batch size | `128` |
| `--max_seq_len` | Maximum sequence length | `100` |
| `--data_fraction` | Fraction of data to use (0.0-1.0) | `1.0` |
| `--seed` | Random seed | `42` |

### Running Experiments

The repository includes pre-configured shell scripts for systematic experiments:

#### FEM Data Experiments (varying data fractions)
```bash
bash run_FEM_10.sh   # 10% of data
bash run_FEM_20.sh   # 20% of data
bash run_FEM_30.sh   # 30% of data
bash run_FEM_40.sh   # 40% of data (optimal)
bash run_FEM_50.sh   # 50% of data
# ... up to run_FEM_90.sh
```

#### Tennessee-Eastman Experiments
```bash
bash run_TE_10.sh    # 10% of data
bash run_TE_20.sh    # 20% of data
# ... similar pattern
```

### Visualization

Use the provided Jupyter notebooks for analysis:

```bash
jupyter notebook notebooks/TSGAN_Example.ipynb
```

Or use the visualization script:
```python
from metrics.visualization import visualization

# Load generated data
visualization(original_data, generated_data, analysis='pca')
visualization(original_data, generated_data, analysis='tsne')
```

## Experiment Scripts

The repository includes automated experiment scripts:

- **Quick tests**: `run_quick_test.sh`, `run_TE_test.sh`
- **CUDA-enabled**: `run_CUDA_dsserver.sh`, `run_TE_CUDA_dsserver.sh`
- **Systematic data fraction experiments**: `run_FEM_*.sh`, `run_TE_*.sh`

## Metrics

The implementation includes comprehensive evaluation metrics:

### 1. Feature Prediction
Measures the ability to predict one feature from others using the synthetic data.

### 2. One-Step-Ahead Prediction
Evaluates temporal coherence by predicting the next time step.

### 3. Re-identification Score
Assesses privacy preservation and diversity of generated samples.

### 4. Visualization Metrics
- **PCA**: Principal Component Analysis for dimensionality reduction
- **t-SNE**: t-Distributed Stochastic Neighbor Embedding for cluster visualization
- **Time-series plots**: Direct comparison of real vs. synthetic sequences

## Results

Key findings from the paper:

| Data Fraction | Speedup | Quality |
|--------------|---------|---------|
| 10% | ~90% | Lower |
| 20% | ~80% | Moderate |
| 30% | ~70% | Good |
| **40%** | **~60%** | **Equal to original** |
| 50%+ | <50% | Marginal improvement |

**Optimal configuration**: Using **40% of original data** achieves the best trade-off between computational efficiency and synthetic data quality.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{neubuerger2024timegan,
  title={TimeGAN for Data-Driven AI in high dimensional Industrial Data},
  author={Neub{\"u}rger, F. and others},
  booktitle={Proceedings of the International Conference on Intelligent Systems},
  year={2024},
  publisher={Springer},
  doi={10.1007/978-981-99-9521-9_36},
  url={https://link.springer.com/chapter/10.1007/978-981-99-9521-9_36}
}
```

## References

This implementation is based on:

**TimeGAN: Time-series Generative Adversarial Networks**  
Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar  
NeurIPS 2019  
[Paper](https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html) | [Original Code](https://github.com/jsyoon0823/TimeGAN)

**PyTorch Implementation**  
[birdx0810/timegan-pytorch](https://github.com/birdx0810/timegan-pytorch)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
