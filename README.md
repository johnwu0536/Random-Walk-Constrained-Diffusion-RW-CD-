# RW-CD: Random-Walk–Constrained Diffusion for Polymer Conformation Sampling

PyTorch implementation of **Random-Walk–Constrained Diffusion (RW-CD)**, a topology-aware generative framework for fast polymer conformation sampling.

## Overview

RW-CD is a SE(3)-equivariant diffusion model that accelerates polymer ensemble generation while preserving physical validity and topology-dependent statistics. The method combines:

- **Graph random-walk prior** for topology-aware initialization
- **SE(3)-equivariant denoiser** based on E(n) Equivariant Graph Neural Networks
- **Physics-constrained guidance** for bond connectivity, bending stiffness, excluded volume, and cycle closure
- **DDIM sampling** for fast generation (20 steps vs 1000)

## System Requirements

- **OS**: Ubuntu 20.04 (tested)
- **Python**: 3.8
- **GPU**: NVIDIA V100 (16GB) or equivalent
- **CUDA**: 11.8 or 12.x
- **Memory**: 16GB GPU RAM, 32GB+ system RAM recommended

## Installation

### 1. Clone or extract the repository

```bash
cd RW-CD
```

### 2. Run setup script

```bash
bash setup.sh
```

This will:
- Create a Python virtual environment
- Install PyTorch with CUDA support
- Install all dependencies
- Create necessary directories

### 3. Activate environment

```bash
source venv/bin/activate
```

## Quick Start

### Generate Synthetic Data

If you don't have MD simulation data, create synthetic data for testing:

```bash
python -c "from utils.dataset import create_synthetic_data; \
           create_synthetic_data(n_samples=10000, n_nodes=50, \
           topology_type='linear', save_path='data/polymer_linear.npz')"
```

### Train Model

Train on linear polymer topology:

```bash
bash scripts/train_linear.sh
```

Or run directly:

```bash
python train.py \
    --data_path data/polymer_linear.npz \
    --topology_type linear \
    --batch_size 256 \
    --num_epochs 100 \
    --checkpoint_dir checkpoints/linear
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir logs/linear
```

### Generate Samples

After training, generate polymer conformations:

```bash
bash scripts/sample_linear.sh
```

Or run directly:

```bash
python sample.py \
    --checkpoint_path checkpoints/linear/final_model.pt \
    --num_samples 1000 \
    --num_sampling_steps 20 \
    --output_path samples/linear_samples.npz
```

## Project Structure

```
RW-CD/
├── models/
│   ├── egnn.py           # SE(3)-equivariant graph neural network
│   ├── diffusion.py      # Random walk prior and diffusion process
│   └── constraints.py    # Physics-based constraints
├── utils/
│   ├── dataset.py        # Dataset and data loading
│   └── evaluation.py     # Evaluation metrics
├── scripts/
│   ├── train_linear.sh   # Training script for linear polymers
│   └── sample_linear.sh  # Sampling script for linear polymers
├── train.py              # Training entry point
├── sample.py             # Sampling entry point
├── requirements.txt      # Python dependencies
├── setup.sh              # Installation script
└── README.md             # This file
```

## Model Architecture

### SE(3)-Equivariant Denoiser

- **Architecture**: E(n) Equivariant Graph Neural Network (EGNN)
- **Layers**: 8 equivariant interaction blocks
- **Hidden dimension**: 256
- **Radial basis functions**: 64 channels, 1.2 nm cutoff
- **Time embedding**: Sinusoidal features (256 dim)

### Diffusion Process

- **Schedule**: Cosine variance schedule
- **Timesteps**: 1000 (training), 20 (sampling with DDIM)
- **Prior**: Graph random-walk prior based on Laplacian
- **Guidance**: Energy-guided score refinement (λ=0.2)

### Physics Constraints

- **Bond connectivity**: Target length 0.28 nm
- **Bending stiffness**: Angular penalties
- **Excluded volume**: Soft repulsion (r₀=0.35 nm)
- **Cycle closure**: For ring polymers

## Training Configuration

### Default Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning rate | 1e-4 | AdamW optimizer |
| Batch size | 256 | Conformations per batch |
| Weight decay | 1e-2 | L2 regularization |
| EMA decay | 0.999 | Exponential moving average |
| Gradient clip | 1.0 | Global norm clipping |
| Physics reg. | 0.01 | Physics regularization weight |

### Memory Optimization

For 16GB GPU:
- Reduce batch size: `--batch_size 128` or `--batch_size 64`
- Reduce model size: `--hidden_dim 128 --num_layers 6`
- Enable gradient checkpointing (requires code modification)

## Topology Support

RW-CD supports three polymer topologies:

### Linear Chains
```bash
python train.py --topology_type linear --data_path data/polymer_linear.npz
```

### Cyclic Rings
```bash
python train.py --topology_type cyclic --data_path data/polymer_cyclic.npz
```

### Branched Polymers
```bash
python train.py --topology_type branched --data_path data/polymer_branched.npz
```

## Data Format

Input data should be in `.npz` format with the following structure:

```python
{
    'coordinates': np.array,  # Shape: (n_samples, n_nodes, 3)
    'topology_type': str,     # 'linear', 'cyclic', or 'branched'
    'node_features': np.array (optional),  # Shape: (n_samples, n_nodes, feat_dim)
    'edge_index': np.array (optional)      # Shape: (2, n_edges)
}
```

## Evaluation

Evaluate generated samples:

```python
from utils.evaluation import compare_distributions, print_evaluation_report
import numpy as np

# Load data
generated = np.load('samples/linear_samples.npz')['coordinates']
reference = np.load('data/polymer_linear.npz')['coordinates']

# Compare
metrics = compare_distributions(generated, reference)
print_evaluation_report(metrics)
```

## Performance

Expected performance on V100 GPU:

- **Training**: ~2-3 hours for 100 epochs (10K samples, batch size 256)
- **Sampling**: ~1000 conformations in <1 minute (20 DDIM steps)
- **Speedup**: 100-1000× faster than MD at matched statistical error

## Troubleshooting

### CUDA Out of Memory

Reduce batch size or model size:
```bash
python train.py --batch_size 64 --hidden_dim 128 --num_layers 6
```

### Training Instability

Increase gradient clipping or reduce learning rate:
```bash
python train.py --grad_clip 0.5 --lr 5e-5
```

### Poor Sample Quality

Increase physics regularization or guidance scale:
```bash
python train.py --physics_reg_weight 0.05
python sample.py --guidance_scale 0.5
```

## Citation

If you use this code, please cite:

```bibtex
@article{rwcd2024,
  title={Random-Walk–Constrained Diffusion for Topology-Aware Polymer Conformation Sampling},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

## License

This implementation is provided for research purposes. Please refer to the original paper for methodology details.

## Acknowledgments

- SE(3)-equivariant architecture based on [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844)
- Diffusion framework inspired by [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- DDIM sampling from [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)

## Contact

For questions or issues, please open an issue on the repository or contact the authors.
