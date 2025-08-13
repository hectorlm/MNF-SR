# EDSR Fine-tuning Instructions

This document explains how to fine-tune a pre-trained EDSR model on the SodiumSR dataset.

## Prerequisites

1. You have a pre-trained EDSR model saved as a `.pt` file
2. Your SodiumSR dataset is properly set up in `~/labspace/MNF_SR_hydra/data/SodiumSR/`
3. The conda environment `envNA` is activated

## Setup Steps

### 1. Configure the Pre-trained Model Path

Edit the `configs/experiment/edsr_finetune.yaml` file and update the following line:

```yaml
pretrained_weights_path: "/path/to/your/pretrained_edsr_model.pt"
```

Replace `/path/to/your/pretrained_edsr_model.pt` with the actual path to your pre-trained model file.

### 2. Optional: Adjust Fine-tuning Parameters

You can modify these parameters in `edsr_finetune.yaml` for better fine-tuning:

```yaml
model:
  optimizer:
    lr: 0.00005          # Lower learning rate for fine-tuning (default: 5e-5)
    
  scheduler:
    patience: 25         # Patience for learning rate reduction
    factor: 0.5          # Factor to reduce learning rate by

trainer:
  min_epochs: 10        # Minimum epochs
  max_epochs: 200       # Maximum epochs (reduced for fine-tuning)

callbacks:
  early_stopping:
    patience: 50        # Early stopping patience
```

### 3. Run Fine-tuning

#### Option A: Using SLURM (Recommended)
```bash
cd ~/labspace/MNF_SR_hydra
sbatch finetune_edsr.sh
```

#### Option B: Direct Execution
```bash
cd ~/labspace/MNF_SR_hydra
conda activate envNA
python src/train.py experiment=edsr_finetune
```

### 4. Monitor Progress

Check the logs:
```bash
# For SLURM jobs
tail -f joblogs/EDSR_finetune_<JOB_ID>.out

# For direct execution
# Logs will appear in the terminal
```

View tensorboard:
```bash
tensorboard --logdir outputs/edsr_finetune/tensorboard/
```

## Key Features of the Fine-tuning Configuration

1. **Lower Learning Rate**: 5e-5 (compared to 2e-4 for training from scratch)
2. **Shorter Training**: 200 max epochs instead of 1000
3. **Early Stopping**: 50 epochs patience
4. **Smaller Batch Size**: 8 instead of 16 for stability
5. **Aggressive LR Scheduling**: Factor 0.5, patience 25

## Expected Outputs

- **Checkpoints**: Saved in `outputs/edsr_finetune/checkpoints/`
- **Logs**: Available in `outputs/edsr_finetune/logs/`
- **Tensorboard**: Available in `outputs/edsr_finetune/tensorboard/`
- **Predictions**: Saved in `outputs/edsr_finetune/predictions/` (if enabled)

## Troubleshooting

### Common Issues:

1. **FileNotFoundError**: Update the `pretrained_weights_path` in the config file
2. **CUDA Out of Memory**: Reduce `batch_size` in the config
3. **Key Mismatch**: The code handles most format differences automatically, but check logs for warnings

### Model Format Support:

The fine-tuning code supports multiple checkpoint formats:
- Lightning checkpoint (`.ckpt`) with `state_dict` key
- PyTorch checkpoint with `model_state_dict` key  
- Direct state dictionary
- Raw model weights

### Verification:

Check if the model loaded correctly by looking for this log message:
```
Successfully loaded pre-trained EDSR weights
```

## Performance Tips

1. **Learning Rate**: Start with 5e-5, reduce if training is unstable
2. **Data Augmentation**: Consider enabling if overfitting occurs
3. **Validation Frequency**: Monitor validation loss closely for early stopping
4. **Layer Freezing**: For very different domains, consider freezing early layers (modify the code)

## Next Steps

After fine-tuning:
1. Test the model: Set `test_after_training: true` in config
2. Compare with baseline model performance
3. Adjust hyperparameters if needed
4. Consider ensemble methods with multiple fine-tuned models
