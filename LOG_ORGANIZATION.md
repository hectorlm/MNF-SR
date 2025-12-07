# Automatic Log File Organization

## Problem
When launching SLURM jobs, two types of log files are created:
1. **Job logs** in `joblogs/` folder: `.log` and `.out` files
2. **Hydra output directories** in `logs/train/runs/`, `logs/train/multiruns/`, or `logs/eval/`

Previously, these were kept separate, making it harder to find all logs related to a specific training/evaluation run.

## Solution
Modified all job scripts to automatically copy the `.log` and `.out` files from `joblogs/` into the corresponding Hydra output directory after the job completes.

## Updated Scripts

### 1. `train_experiment.sh`
**Changes:**
- After training completes, finds the most recent Hydra directory in `logs/train/runs/` or `logs/train/multiruns/`
- Copies both `{EXP}_{SLURM_JOB_ID}.log` and `MNF_SR_single_{SLURM_JOB_ID}.out` to the Hydra directory

**Example:**
```
Training job 1234567 creates:
  joblogs/ynet_1234567.log
  joblogs/MNF_SR_single_1234567.out
  logs/train/runs/2025-10-10_09-30-00/

After completion, both log files are copied to:
  logs/train/runs/2025-10-10_09-30-00/ynet_1234567.log
  logs/train/runs/2025-10-10_09-30-00/MNF_SR_single_1234567.out
```

### 2. `eval_ynet.sh`
**Changes:**
- After evaluation completes, finds the most recent Hydra directory in `logs/eval/`
- Copies `ynet_eval_{SLURM_JOB_ID}.log` and `YNET_eval_{SLURM_JOB_ID}.out`

### 3. `eval_ynet_test.sh`
**Changes:**
- After evaluation completes, finds the most recent Hydra directory in `logs/eval/`
- Copies `ynet_test_{SLURM_JOB_ID}.log` and `ynet_test_{SLURM_JOB_ID}.out`

### 4. `eval_ynet_sharp_test.sh`
**Changes:**
- After evaluation completes, finds the most recent Hydra directory in `logs/eval/`
- Copies `ynet_sharp_test_{SLURM_JOB_ID}.log` and `ynet_sharp_test_{SLURM_JOB_ID}.out`

## How It Works

The script logic:
```bash
# 1. Run the job and create log
python src/train.py experiment=$EXP > "joblogs/${EXP}_${SLURM_JOB_ID}.log"

# 2. Find the Hydra output directory (most recent one)
HYDRA_DIR=$(find logs/train/runs -type d -name "20*" 2>/dev/null | tail -1)

# 3. Copy logs to Hydra directory
if [ -n "$HYDRA_DIR" ] && [ -d "$HYDRA_DIR" ]; then
    cp "joblogs/${EXP}_${SLURM_JOB_ID}.log" "$HYDRA_DIR/"
    cp "joblogs/MNF_SR_single_${SLURM_JOB_ID}.out" "$HYDRA_DIR/"
    echo "✅ Logs saved to $HYDRA_DIR"
fi
```

## Benefits

1. **Centralized logs**: All logs related to a run are in one directory
2. **Easy archiving**: Can archive/backup entire Hydra output directories with all logs
3. **Better organization**: Navigate directly to `logs/train/runs/2025-10-10_XX-XX-XX/` to find everything
4. **Original logs preserved**: Original files in `joblogs/` are kept (copied, not moved)

## Directory Structure After Job Completion

```
logs/train/runs/2025-10-10_09-30-00/
├── checkpoints/
│   ├── epoch_100_loss_0.0234.ckpt
│   └── last.ckpt
├── .hydra/
│   ├── config.yaml
│   ├── hydra.yaml
│   └── overrides.yaml
├── tensorboard/
│   └── ...
├── ynet_1234567.log          # ← NEW: Copied from joblogs/
└── MNF_SR_single_1234567.out # ← NEW: Copied from joblogs/

joblogs/
├── ynet_1234567.log          # ← Original still here
└── MNF_SR_single_1234567.out # ← Original still here
```

## Usage

No changes needed to how you launch jobs! Just use the scripts as before:

```bash
# Training
sbatch --export=EXP=ynet train_experiment.sh

# Evaluation
sbatch eval_ynet_test.sh
sbatch eval_ynet_sharp_test.sh
```

The log copying happens automatically at the end of each job.

## Notes

- Original log files in `joblogs/` are **preserved** (not deleted)
- If Hydra directory cannot be found, a warning is printed but the job doesn't fail
- The script finds the most recent Hydra directory created during the job run
- Works for both single runs (`logs/train/runs/`) and multiruns (`logs/train/multiruns/`)
