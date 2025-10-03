#!/bin/bash
#SBATCH --job-name=EDSR_eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -p radiology,a100_short,a100_long
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=joblogs/EDSR_eval_%A.out

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra

# Run evaluation experiment
python src/eval.py +experiment=edsr_eval > "joblogs/edsr_eval_$SLURM_JOB_ID.log"
