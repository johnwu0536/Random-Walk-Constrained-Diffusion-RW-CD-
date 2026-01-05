#!/bin/bash
# Setup script for RW-CD on Ubuntu 20.04 with Python 3.8

set -e

echo "=== RW-CD Setup Script ==="
echo "Environment: Ubuntu 20.04, Python 3.8, V100 GPU"
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

if [[ ! "$PYTHON_VERSION" =~ ^3\.8 ]]; then
    echo "Warning: This script is designed for Python 3.8"
    echo "Current version: $PYTHON_VERSION"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo "CUDA detected:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    echo ""
else
    echo "Warning: nvidia-smi not found. GPU may not be available."
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
echo "Installing PyTorch with CUDA 11.8 support..."
echo "Note: Adjust CUDA version if needed"
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
echo "Installing other dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating project directories..."
mkdir -p data
mkdir -p checkpoints
mkdir -p logs
mkdir -p samples
mkdir -p results

# Test installation
echo ""
echo "Testing installation..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "=== Setup Complete ==="
echo "To activate the environment, run: source venv/bin/activate"
echo ""
echo "Quick start:"
echo "  1. Train: python train.py --data_path data/polymer_data.npz --topology_type linear"
echo "  2. Sample: python sample.py --checkpoint_path checkpoints/final_model.pt --num_samples 1000"
echo ""
