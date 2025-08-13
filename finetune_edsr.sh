#!/bin/bash
#SBATCH --job-name=EDSR_finetune
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -p radiology,a100_short,a100_long
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=joblogs/EDSR_finetune_%A.out

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra

# Run fine-tuning experiment
python src/train.py experiment=edsr_finetune > "joblogs/edsr_finetune_$SLURM_JOB_ID.log"
