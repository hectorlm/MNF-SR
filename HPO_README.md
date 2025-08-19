# Hyperparameter Optimization Summary

## UNet Multichannel HPO Configuration

### **Search Space:**
- **`model.net.num_pool_layers`**: 2, 3, 4 (3 options)
- **`model.net.chans`**: 32, 64, 128 (3 options) 
- **`data.batch_size`**: 16, 32, 64 (3 options)

**Total combinations**: 3 × 3 × 3 = 27 trials

### **Model Architecture:**
- **Input channels**: 4 (multi-channel input)
- **Output channels**: 1 (single-channel super-resolution output)
- **Base model**: UNet
- **Target**: `src.models.components.unet.UNet`

### **Optimization Settings:**
- **Study name**: `unet_multichannel_hpo`
- **Direction**: minimize `val/total_loss`
- **Sampler**: TPESampler with 9 random startup trials
- **Parallel jobs**: 10
- **Timeout**: 8 hours per trial

---

## YNet HPO Configuration (for comparison)

### **Search Space:**
- **`model.net.num_pool_layers`**: 2, 3, 4 (3 options)
- **`model.net.chans`**: 32, 64 (2 options)
- **`data.batch_size`**: 16, 32, 64 (3 options)

**Total combinations**: 3 × 2 × 3 = 18 trials

---

## How to Run

### **UNet Multichannel HPO:**
```bash
sbatch hpo_unet_multichannel.sh
```

### **Monitor Progress:**
```bash
# Check job status
squeue -u $USER

# Monitor log output
tail -f joblogs/unet_multichannel_hpo_<JOB_ID>.log

# Check results directory
ls -la logs/train/multiruns/
```

### **Analyze Results:**
```bash
# After completion, analyze the results
python analyze_hpo_results.py logs/train/multiruns/YYYY-MM-DD_HH-MM-SS/
```

---

## Expected Directory Structure (after completion)

```
logs/train/multiruns/YYYY-MM-DD_HH-MM-SS/
├── 0/ ... 26/               # 27 trials (0-26)
├── .submitit/               # SLURM management
└── optuna_journal.log       # Optimization history (auto co-located!)
```

The HPO will automatically test all combinations and find the optimal hyperparameters for your UNet multichannel model!
