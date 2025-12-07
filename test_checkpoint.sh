#!/bin/bash
#SBATCH --job-name=test_ynet
#SBATCH --output=joblogs/test_ynet_%j.log
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mnf_sr

# Set checkpoint path (edit this to your checkpoint)
CKPT_PATH="/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt"

# Run testing
echo "Testing checkpoint: $CKPT_PATH"
python test_trained_model.py --ckpt_path "$CKPT_PATH"

echo "Testing complete!"
