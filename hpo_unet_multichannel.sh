#!/bin/bash
#SBATCH --job-name=UNet_Multichannel_HPO
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -p radiology,a100_short,a100_long
#SBATCH --gres=gpu:0
#SBATCH --time=48:00:00
#SBATCH --output=joblogs/unet_multichannel_hpo_%A.out

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra
export PYTHONPATH=$PYTHONPATH:$(pwd)
export PROJECT_ROOT=$(pwd)

# Run hyperparameter optimization using the absolute path to the python executable
/gpfs/home/demouh01/.conda/envs/envNA/bin/python src/train.py --multirun -m hparams_search=unet_multichannel_optuna > "joblogs/unet_multichannel_hpo_$SLURM_JOB_ID.log"
