#!/bin/bash

# Script to test a trained model checkpoint
# Usage: ./test_checkpoint_job.sh <checkpoint_path> [experiment_name]
#
# Example:
#   ./test_checkpoint_job.sh /path/to/checkpoint.ckpt ynet_attention

# Check if checkpoint path is provided
if [ -z "$1" ]; then
    echo "Error: Checkpoint path is required"
    echo "Usage: $0 <checkpoint_path> [experiment_name]"
    echo ""
    echo "Example:"
    echo "  $0 /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt ynet_attention"
    exit 1
fi

CKPT_PATH="$1"
EXP_NAME="${2:-ynet_attention}"  # Default to ynet_attention if not provided

# Check if checkpoint file exists
if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Checkpoint file not found: $CKPT_PATH"
    exit 1
fi

echo "Submitting test job for checkpoint: $CKPT_PATH"
echo "Using experiment config: $EXP_NAME"

# Submit the job using sbatch with environment variables
sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=test_${EXP_NAME}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -p radiology,a100_dev,a100_short,a100_long
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=joblogs/test_${EXP_NAME}_%j.log

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra

echo "=========================================="
echo "Testing checkpoint: $CKPT_PATH"
echo "Experiment: $EXP_NAME"
echo "Job ID: \$SLURM_JOB_ID"
echo "=========================================="

# Run testing using the train script with test mode
python src/train.py \
    experiment=$EXP_NAME \
    ckpt_path="$CKPT_PATH" \
    train=false \
    test=true \
    test_after_training=false

echo "=========================================="
echo "Testing complete!"
echo "=========================================="
EOF

echo "Job submitted successfully!"
