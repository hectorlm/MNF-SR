# EDSR Model Evaluation Instructions

This document explains how to evaluate the pre-trained EDSR model on your SodiumSR dataset to establish baseline performance before fine-tuning.

## Purpose

The evaluation configuration allows you to:
1. Test the pre-trained RGB EDSR model on grayscale sodium MRI data
2. Get baseline performance metrics (PSNR, SSIM, MAE, MS-SSIM)
3. Generate prediction samples for visual inspection
4. Establish a performance benchmark for comparison with fine-tuned models

## Configuration Overview: `edsr_eval.yaml`

### Key Features:
- **Training Disabled**: `train: false` - Only runs evaluation
- **Channel Adaptation**: Automatically converts RGB weights to grayscale
- **Larger Batch Size**: 16 (since no gradient computation needed)
- **Prediction Saving**: Saves output images for visual inspection
- **Comprehensive Metrics**: SSIM, L1, VGG perceptual loss, plus PSNR, MAE, MS-SSIM

### Model Configuration:
```yaml
model:
  net:
    scale: 2              # 2x super-resolution
    in_channels: 1        # Grayscale input
    out_channels: 1       # Grayscale output
    n_resblocks: 32       # Full model architecture
    n_feats: 256          # Feature channels
```

## How to Run Evaluation

### Prerequisites
1. Pre-trained EDSR model file: `EDSR_x2.pt`
2. SodiumSR dataset properly set up
3. Environment `envNA` activated

### Option 1: Using SLURM (Recommended)
```bash
cd ~/labspace/MNF_SR_hydra
sbatch eval_edsr.sh
```

### Option 2: Direct Execution
```bash
cd ~/labspace/MNF_SR_hydra
conda activate envNA
python src/train.py experiment=edsr_eval
```

### Option 3: Interactive Testing (specific test set only)
```bash
python src/eval.py experiment=edsr_eval ckpt_path=null
```

## Expected Outputs

### 1. Performance Metrics
The evaluation will generate metrics on the test set:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)
- **MAE** (Mean Absolute Error)
- **MS-SSIM** (Multi-Scale SSIM)
- **Total Loss** (Combined weighted loss)

### 2. Saved Predictions
- Location: `outputs/edsr_eval/predictions/`
- Format: `.h5` files containing low-res input, high-res target, and super-resolved output
- Use for visual quality assessment

### 3. Logs and Metrics
- **Terminal logs**: Real-time progress and final metrics
- **TensorBoard logs**: `outputs/edsr_eval/tensorboard/`
- **File logs**: `joblogs/edsr_eval_<JOB_ID>.log`

## Understanding the Results

### Baseline Performance Interpretation:
- **High PSNR/SSIM**: Model adapts well to sodium MRI despite RGB training
- **Low PSNR/SSIM**: Significant domain gap, fine-tuning essential
- **Visual artifacts**: Check prediction samples for typical issues

### Expected Challenges:
1. **Domain Gap**: RGB natural images vs. grayscale medical images
2. **Texture Differences**: Natural vs. anatomical textures
3. **Intensity Distributions**: Different dynamic ranges

## Next Steps Based on Results

### If Performance is Good (PSNR > 25, SSIM > 0.7):
- Proceed with fine-tuning using `edsr_finetune.yaml`
- Use conservative learning rates
- Focus on domain-specific improvements

### If Performance is Poor (PSNR < 20, SSIM < 0.5):
- Consider more aggressive fine-tuning
- Experiment with different loss weight combinations
- Possibly train from scratch on sodium data

## Monitoring Evaluation

### Check Progress:
```bash
# For SLURM jobs
squeue -u $USER
tail -f joblogs/EDSR_eval_<JOB_ID>.out

# View TensorBoard
tensorboard --logdir outputs/edsr_eval/tensorboard/
```

### Quick Metrics Check:
Look for final test metrics in the log output:
```
test/total_loss: X.XXXX
test/accuracy_ssim: X.XXXX
test/data_consistency_l1: X.XXXX
test/perceptual_vgg: X.XXXX
test/psnr: XX.XX
test/ssim: 0.XXXX
test/mae: X.XXXX
test/ms_ssim: 0.XXXX
```

## Troubleshooting

### Common Issues:
1. **File Not Found**: Update `pretrained_weights_path` in config
2. **CUDA Memory**: Reduce batch_size in config
3. **Data Loading**: Verify SodiumSR dataset structure

### Channel Adaptation Verification:
Check for these log messages:
```
Adapted head.0.weight from torch.Size([256, 3, 3, 3]) to torch.Size([256, 1, 3, 3])
Adapted tail.1.weight from torch.Size([3, 256, 3, 3]) to torch.Size([1, 256, 3, 3])
Successfully loaded pre-trained EDSR weights
```

## Performance Comparison Template

Create a comparison table for different models:

| Model | PSNR | SSIM | MAE | MS-SSIM | Notes |
|-------|------|------|-----|---------|-------|
| Pre-trained EDSR | XX.X | 0.XXX | X.XXX | 0.XXX | Baseline |
| Fine-tuned EDSR | XX.X | 0.XXX | X.XXX | 0.XXX | After tuning |
| From-scratch EDSR | XX.X | 0.XXX | X.XXX | 0.XXX | No pre-training |

This evaluation provides crucial baseline metrics for assessing the effectiveness of your fine-tuning approach.
