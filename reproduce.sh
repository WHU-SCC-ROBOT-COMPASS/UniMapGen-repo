#!/bin/bash
# UniMapGen Reproduction Script
# Paper: UniMapGen: A Generative Framework for Large-Scale Map Construction from Multi-modal Data
# https://arxiv.org/abs/2509.22262

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$SCRIPT_DIR/env"
CONDA_PKGS="$SCRIPT_DIR/.conda_pkgs"

echo "============================================================"
echo "UniMapGen Reproduction Script"
echo "============================================================"

# Check Python version
echo ""
echo "[1/6] Checking Python version..."
if [ -d "$ENV_DIR" ]; then
    PYTHON_VERSION=$("$ENV_DIR/bin/python" --version 2>&1 | awk '{print $2}')
    echo "Conda env found: $ENV_DIR"
    echo "Python version: $PYTHON_VERSION"
else
    echo "Creating conda environment..."
    echo ""
    echo "[2/6] Creating conda environment at $ENV_DIR..."
    /home/lenovo/miniconda3/bin/conda create \
        --prefix "$ENV_DIR" \
        python=3.10 -y --solver classic 2>&1 | grep -v "^$" | tail -5
fi

# Install dependencies
echo ""
echo "[3/6] Installing PyTorch (CUDA)..."
"$ENV_DIR/bin/pip" install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118 2>&1 | grep -E "(Successfully|already)" | tail -5

echo ""
echo "[4/6] Installing project dependencies..."
"$ENV_DIR/bin/pip" install transformers accelerate numpy pillow \
    opencv-python-headless scipy scikit-learn pyyaml tqdm einops timm \
    deepspeed 2>&1 | grep -E "(Successfully|already)" | tail -5

# Verify imports
echo ""
echo "[5/6] Verifying imports..."
"$ENV_DIR/bin/python" -c "
from data_types import VectorLine, MapState, MultiModalInput, GenerationMode
from map_serialization import MapSerializer, create_serialized_sequence
from vector_tokenizer import VectorTokenizer, VectorDetokenizer
from bev_encoder import BEVEncoder
from pv_encoder import PVEncoder, PVEncoder3D, PVEncoderViT
from evaluation import Evaluator
from dataset_loader import OpenSatMapDataset
from unimapgen_model import UniMapGen, UniMapGenConfig, create_unimapgen
print('  All imports successful!')
"

# Run demo
echo ""
echo "[6/6] Running demo..."
"$ENV_DIR/bin/python" "$SCRIPT_DIR/main.py" demo

echo ""
echo "============================================================"
echo "Setup completed successfully!"
echo "============================================================"
echo ""
echo "To activate the environment:"
echo "  source $SCRIPT_DIR/env_setup.sh"
echo ""
echo "To train:"
echo "  $ENV_DIR/bin/python $SCRIPT_DIR/main.py train --data_root ./data"
echo ""
echo "To evaluate:"
echo "  $ENV_DIR/bin/python $SCRIPT_DIR/main.py eval --checkpoint ./outputs/best_checkpoint.pt --data_root ./data"
echo ""
echo "To run inference:"
echo "  $ENV_DIR/bin/python $SCRIPT_DIR/main.py inference --checkpoint ./outputs/best_checkpoint.pt --image path/to/image.png"
echo ""
echo "For multi-GPU training with DeepSpeed:"
echo "  deepspeed $SCRIPT_DIR/main.py train --data_root ./data --deepspeed_config ds_config.json"
echo ""
echo "============================================================"
