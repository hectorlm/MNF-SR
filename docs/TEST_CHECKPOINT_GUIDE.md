# Testing Trained Model from Job 9207111

## Job Summary
- **Job ID**: 9207111
- **Training Time**: Oct 3, 2025, 18:30 - 21:38 (3h 8min)
- **Final Epoch**: 409
- **Best Validation Loss**: 0.1672 (epoch 390)
- **Output Directory**: `/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/`

## Available Checkpoints

Located in: `/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/`

1. **Best model** (recommended): `epoch_390_loss_0.1672.ckpt` (125 MB)
2. `epoch_406_loss_0.1677.ckpt` (125 MB)
3. `epoch_409_loss_0.1678.ckpt` (125 MB)
4. `last.ckpt` (125 MB) - last training epoch

## Testing Options

### Option 1: Using the Custom Test Script (Most Control)

This standalone script tests on Subj1 (test set) and computes detailed metrics:

```bash
# Run interactively (recommended for first test)
python test_trained_model.py \
    --ckpt_path /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt

# Or submit as SLURM job
sbatch test_checkpoint.sh
```

**What it does:**
- Loads the trained model from checkpoint
- Runs inference on all test slices (Subj1)
- Computes PSNR and SSIM metrics
- Saves prediction visualizations to `test_results/`
- Generates comparison images showing: LR input, HR anatomical (PD), prediction, and ground truth

**Output:**
- `test_results/test_metrics.txt` - Summary statistics
- `test_results/Subj1_slice000_pred.npy` - Raw predictions (standardized)
- `test_results/Subj1_slice000_comparison.png` - Visual comparison

**Pros:** Full control, detailed metrics, nice visualizations
**Cons:** Separate script to maintain

### Option 2: Using Hydra Train Script (Simplest)

Since you have `test_after_training: true` in your config, you can simply run:

```bash
python src/train.py \
    experiment=ynet_attention \
    ckpt_path=/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt \
    train=false \
    test=true
```

Or create a simple SLURM script:
```bash
#!/bin/bash
#SBATCH --job-name=test_ynet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source ~/miniconda3/etc/profile.d/conda.sh
conda activate mnf_sr

python src/train.py \
    experiment=ynet_attention \
    ckpt_path=/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt \
    train=false \
    test=true
```

**Pros:** Uses existing infrastructure, minimal code
**Cons:** Less control over output format

### Option 3: Using Existing Eval Script

There's already an evaluation script. Edit `configs/experiment/ynet_eval.yaml` to add:

```yaml
ckpt_path: /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt
```

Then run:
```bash
sbatch eval_ynet.sh
```

**Pros:** Uses existing evaluation pipeline
**Cons:** Need to update config file, uses sodiumsr datamodule (not NaSR)

### Option 4: Interactive Testing with Python

```python
import torch
from src.models.sodiumsr_module import SodiumSRLitModule
from src.data.nasr_datamodule import NaSRDataModule

# Load checkpoint
ckpt_path = "/gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs/2025-10-03_18-30-07/checkpoints/epoch_390_loss_0.1672.ckpt"
model = SodiumSRLitModule.load_from_checkpoint(ckpt_path)
model.eval()
model = model.cuda()

# Load test data
dm = NaSRDataModule(
    data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
    cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
    suffix="_masked_norm",
    batch_size=32,
    val_subjects=["Subj2", "Subj3"],
    normalization_method="standardize"
)
dm.setup(stage="test")

# Run inference
test_loader = dm.test_dataloader()
with torch.no_grad():
    for batch in test_loader:
        inputs, targets, metadata = batch
        inputs = inputs.cuda()
        predictions = model(inputs)
        # Do something with predictions
        break
```

## Model Configuration

- **Architecture**: YNetAblation with attention gates
- **Input**: 4 channels [rNa_lr, PD, T1, T2]
- **Output**: 1 channel [rNa_hr_registered]
- **Preprocessing**: Z-score standardization (mean=0, std=1)
- **Loss Functions**:
  - SSIM (weight: 0.89)
  - L1 (weight: 0.1)
  - VGG perceptual (weight: 0.01)
- **Test Subject**: Subj1 (not used in training/validation)

## Expected Results

The test script will generate:
1. **Metrics file** with PSNR and SSIM statistics
2. **Comparison images** showing side-by-side LR input, HR anatomical, prediction, and ground truth
3. **Raw predictions** as .npy files (standardized values)

## Troubleshooting

### If test fails with KeyError
The fix for metadata handling is already in place. If you still see errors, make sure you're using the updated code.

### If predictions look strange
Remember that the model outputs are in **standardized space** (mean=0, std=1), not [0, 1]. The visualization script normalizes them per-image for display.

### If you want to test a different checkpoint
Edit the `CKPT_PATH` variable in `test_checkpoint.sh` or pass it via `--ckpt_path` argument.

## Next Steps

1. **Run the test**: `python test_trained_model.py --ckpt_path <path>`
2. **Analyze results**: Check PSNR/SSIM metrics in `test_results/test_metrics.txt`
3. **Visual inspection**: Review comparison images in `test_results/`
4. **Registration quality**: If some slices look poorly aligned, run `python analyze_registration_quality.py` to identify problem subjects

## Files Created

- `test_trained_model.py` - Standalone test script with metrics computation
- `test_checkpoint.sh` - SLURM batch script to run testing
- `TEST_CHECKPOINT_GUIDE.md` - This guide
