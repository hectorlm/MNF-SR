#!/bin/bash
# Quick verification that losses work with standardized data

echo "=========================================="
echo "Testing Loss Functions with Standardization"
echo "=========================================="
echo ""

# Activate conda environment
source ~/.bashrc
conda activate envNA

# Run the test
python test_losses_standardized.py

echo ""
echo "If all tests passed, you're ready to train!"
echo ""
echo "Next steps:"
echo "  1. Clear cache:  rm -rf ~/labspace/MNF_SR_hydra/data/NaSR/cache/*"
echo "  2. Train model:  sbatch --export=EXP=ynet_attention train_experiment.sh"
echo ""
