#!/bin/bash
#SBATCH --job-name=MNF_SR_single
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -p radiology,a100_short,a100_long
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=joblogs/MNF_SR_single_%A.out

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra

# Run training with optional checkpoint resumption
if [ -n "$CKPT" ]; then
    echo "Resuming training from checkpoint: $CKPT"
    python src/train.py experiment=$EXP ckpt_path=$CKPT > "joblogs/$EXP-$SLURM_JOB_ID.log"
else
    echo "Starting fresh training"
    python src/train.py experiment=$EXP > "joblogs/$EXP-$SLURM_JOB_ID.log"
fi

# Extract the Hydra output directory from the log file (strip ANSI color codes)
HYDRA_DIR=$(grep "Output dir:" "joblogs/$EXP-$SLURM_JOB_ID.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | sed 's/.*Output dir: *//' | tr -d '[:space:]')

# Move log files to Hydra output directory if it exists
if [ -n "$HYDRA_DIR" ] && [ -d "$HYDRA_DIR" ]; then
    echo "Moving logs to: $HYDRA_DIR"
    mv "joblogs/$EXP-$SLURM_JOB_ID.log" "$HYDRA_DIR/"
    mv "joblogs/MNF_SR_single_$SLURM_JOB_ID.out" "$HYDRA_DIR/"
    echo "✅ Logs moved to $HYDRA_DIR"
else
    echo "⚠️  Could not find hydra output directory: $HYDRA_DIR"
fi
