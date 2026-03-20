#!/bin/bash
# Convenience script to activate the UniMapGen conda environment
# Usage: source env_setup.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$SCRIPT_DIR/env"

if [ -d "$ENV_DIR" ]; then
    export PATH="$ENV_DIR/bin:$PATH"
    export CONDA_DEFAULT_ENV=unimapgen
    export CONDA_PREFIX="$ENV_DIR"
    echo "UniMapGen environment activated: $ENV_DIR"
    echo "Python: $(which python)"
else
    echo "Error: env directory not found at $ENV_DIR"
    echo "Run 'bash reproduce.sh' first to create the environment."
fi
