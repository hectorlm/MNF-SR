# Quick Test Job Launcher

## Usage

```bash
./test_checkpoint_job.sh <checkpoint_path> [experiment_name]
```

## Examples

### Test the best checkpoint from job 9207111
```bash
./test_checkpoint_job.sh \
    /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt \
    ynet_attention
```

### Test with just the checkpoint path (defaults to ynet_attention)
```bash
./test_checkpoint_job.sh \
    /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt
```

### Test the last checkpoint
```bash
./test_checkpoint_job.sh \
    /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/last.ckpt
```

## What it does

1. **Validates** the checkpoint file exists
2. **Submits** a SLURM batch job with GPU resources
3. **Runs** testing on the test set (Subj1) using the specified experiment config
4. **Saves** results to the experiment's output directory
5. **Logs** output to `joblogs/test_{experiment_name}_{job_id}.log`

## Job Configuration

- **Partition**: radiology, a100_dev, a100_short, a100_long (in that order)
- **GPU**: 1 GPU
- **CPUs**: 16 cores
- **Memory**: 32 GB
- **Time limit**: 4 hours
- **Output**: `joblogs/test_<experiment>_<jobid>.log`

## Parameters

### Required
- `checkpoint_path`: Full path to the `.ckpt` file you want to test

### Optional
- `experiment_name`: Name of the experiment config (default: `ynet_attention`)
  - Options: `ynet_attention`, `unet`, `edsr`, etc.

## Output Location

Results will be saved in the experiment's output directory, typically:
```
logs/train/runs/<timestamp>/predictions/
```

You can also check the predictions directory specified in your experiment config.

## Checking Job Status

```bash
# Check if job is running
squeue -u $USER

# Check job log in real-time
tail -f joblogs/test_ynet_attention_<jobid>.log

# Find the job ID from the submission output
```

## Common Checkpoints from Job 9207111

All located in: `/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/`

1. **Best validation loss**: `epoch_390_loss_0.1672.ckpt` ⭐ **Recommended**
2. `epoch_406_loss_0.1677.ckpt`
3. `epoch_409_loss_0.1678.ckpt`
4. **Last epoch**: `last.ckpt`

## Troubleshooting

### Checkpoint not found
```bash
# List available checkpoints
ls -lh /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/*/checkpoints/
```

### Job fails immediately
Check the log file for errors:
```bash
cat joblogs/test_ynet_attention_<jobid>.log
```

### Need to cancel the job
```bash
scancel <jobid>
```

## Comparison with Other Testing Methods

| Method | Use Case | Command |
|--------|----------|---------|
| **test_checkpoint_job.sh** | Quick batch testing | `./test_checkpoint_job.sh <ckpt>` |
| **test_trained_model.py** | Detailed metrics & visualizations | `python test_trained_model.py --ckpt_path <ckpt>` |
| **src/train.py** | Direct Hydra testing | `python src/train.py experiment=... ckpt_path=...` |
| **eval_ynet.sh** | Evaluation pipeline | `sbatch eval_ynet.sh` |

## Notes

- The script uses `src/train.py` with `train=false test=true` to leverage the existing training infrastructure
- Test results include the metadata fix for proper filename generation
- Testing runs on Subj1 which was not used during training
- Results use z-score standardization (mean=0, std=1) as configured in the datamodule
