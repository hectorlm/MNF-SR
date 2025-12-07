# Improved Log Organization System

## Changes Made

### 1. Enhanced Method for Finding Hydra Directories

**Previous approach:** Used `find` to get the most recent directory, which could be unreliable with multiple concurrent jobs.

**New approach:** Extracts the exact Hydra output directory path from the log file itself.

```bash
# Extract from log: "Output dir: /path/to/logs/train/runs/2025-10-10_XX-XX-XX"
HYDRA_DIR=$(grep "Output dir:" "joblogs/$EXP-$SLURM_JOB_ID.log" | tail -1 | sed 's/.*Output dir: //' | tr -d '[:space:]')
```

**Benefits:**
- ✅ Always gets the correct directory (no guessing)
- ✅ Works reliably with concurrent jobs
- ✅ Matches the exact timestamp from Hydra

### 2. Changed from Copy to Move

**Previous:** Log files were copied (kept duplicates in `joblogs/`)  
**New:** Log files are moved (cleaner, no duplicates)

```bash
# Old: cp "joblogs/..." "$HYDRA_DIR/"
# New: mv "joblogs/..." "$HYDRA_DIR/"
```

### 3. Scripts Updated

All job scripts now use the improved method:

1. ✅ **train_experiment.sh** - Training jobs
2. ✅ **eval_ynet.sh** - YNet evaluation
3. ✅ **eval_ynet_test.sh** - YNet test evaluation
4. ✅ **eval_ynet_sharp_test.sh** - YNet sharp test evaluation

### 4. Migration Script Created

**File:** `move_existing_logs.sh`

A script to migrate all existing log files from `joblogs/` to their corresponding Hydra directories.

**Usage:**
```bash
./move_existing_logs.sh
```

**What it does:**
- Scans all `.log` files in `joblogs/`
- Extracts the Hydra output directory from each log
- Moves both `.log` and corresponding `.out` files
- Provides a summary report

## How It Works

### Step-by-Step Process

1. **Job runs** and creates log file: `joblogs/ynet-1234567.log`

2. **Python script outputs** the Hydra directory:
   ```
   Output dir: /path/to/logs/train/runs/2025-10-10_09-30-00
   ```

3. **Script extracts** this path from the log file

4. **Log files are moved** to that directory:
   ```
   joblogs/ynet-1234567.log → logs/train/runs/2025-10-10_09-30-00/ynet-1234567.log
   joblogs/MNF_SR_single_1234567.out → logs/train/runs/2025-10-10_09-30-00/MNF_SR_single_1234567.out
   ```

## Result

### Before
```
joblogs/
├── ynet-1234567.log
├── MNF_SR_single_1234567.out
└── ... (many log files)

logs/train/runs/2025-10-10_09-30-00/
├── checkpoints/
├── .hydra/
└── tensorboard/
```

### After
```
joblogs/
└── (empty or only logs from running jobs)

logs/train/runs/2025-10-10_09-30-00/
├── checkpoints/
├── .hydra/
├── tensorboard/
├── ynet-1234567.log          # ← Moved here!
└── MNF_SR_single_1234567.out # ← Moved here!
```

## Advantages Over Previous Method

1. **Accurate Directory Matching**
   - Old: Guessed based on file timestamps
   - New: Extracts exact path from log

2. **Concurrent Job Safety**
   - Old: Could mix up logs from multiple jobs
   - New: Each log knows its own directory

3. **Cleaner Filesystem**
   - Old: Duplicates in both locations
   - New: Files moved to final location only

4. **Better Timestamp Sync**
   - Old: File timestamps vs directory names
   - New: Exact match from Hydra's own output

## Migration of Existing Logs

To move all existing logs in `joblogs/` to their Hydra directories:

```bash
# Run the migration script
./move_existing_logs.sh
```

The script will:
- Process each `.log` file
- Find its corresponding `.out` file
- Move both to the correct Hydra directory
- Report success/failure for each

**Example output:**
```
Processing: joblogs/ynet-1234567.log
  Moving joblogs/ynet-1234567.log to logs/train/runs/2025-10-10_09-30-00/
  Moving joblogs/MNF_SR_single_1234567.out to logs/train/runs/2025-10-10_09-30-00/
  ✅ Success

================================================================
Summary:
  Moved: 42 log file(s)
  Failed: 0 log file(s)
================================================================
```

## Usage

No changes needed! Just launch jobs as before:

```bash
# Training
sbatch --export=EXP=ynet train_experiment.sh

# Evaluation
sbatch eval_ynet_test.sh
```

The log files will automatically be moved to the correct Hydra directory when the job completes.

## Troubleshooting

If logs don't move:
1. Check that the log contains "Output dir:" line
2. Verify the directory path exists
3. Check file permissions
4. Look for error messages in the SLURM output

The script will print warnings if it can't find or move files, but won't fail the job.
