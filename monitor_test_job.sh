#!/bin/bash
# Monitor test job and verify predictions

JOB_ID=$1

if [ -z "$JOB_ID" ]; then
    echo "Usage: $0 <job_id>"
    echo "Example: $0 9234101"
    exit 1
fi

echo "Monitoring job $JOB_ID..."
echo ""

# Check job status
echo "Job Status:"
squeue -j $JOB_ID 2>/dev/null || echo "Job not found in queue (may have completed)"
echo ""

# Find log file
LOG_FILE=$(ls -t joblogs/*${JOB_ID}*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "Log file not found yet. Job may still be starting..."
    exit 0
fi

echo "Log file: $LOG_FILE"
echo ""

# Check for errors
ERROR_COUNT=$(grep -i "error\|traceback\|keyerror" "$LOG_FILE" 2>/dev/null | wc -l)
if [ "$ERROR_COUNT" -gt 0 ]; then
    echo "⚠️  Found $ERROR_COUNT error(s) in log file"
    echo "Recent errors:"
    grep -i "error\|traceback\|keyerror" "$LOG_FILE" | tail -10
    echo ""
else
    echo "✅ No errors found so far"
    echo ""
fi

# Check for test completion
if grep -q "Testing DataLoader" "$LOG_FILE" 2>/dev/null; then
    echo "✅ Testing phase started"
    
    # Check if predictions were saved
    if grep -q "predictions" "$LOG_FILE" 2>/dev/null; then
        echo "✅ Predictions being saved"
    fi
fi

# Find predictions directory
echo ""
echo "Looking for predictions..."
PRED_DIRS=$(find /gpfs/data/regattelab/home/demouh01/MNF_SR_hydra/logs/train/runs -name "predictions" -type d -newer "$LOG_FILE" 2>/dev/null)

if [ -n "$PRED_DIRS" ]; then
    echo "Found new predictions directory:"
    for dir in $PRED_DIRS; do
        echo "  $dir"
        FILE_COUNT=$(ls "$dir"/*_sr.png 2>/dev/null | wc -l)
        if [ "$FILE_COUNT" -gt 0 ]; then
            echo "  Contains $FILE_COUNT prediction files"
        fi
    done
else
    echo "No new predictions found yet"
fi

echo ""
echo "To view the full log:"
echo "  tail -f $LOG_FILE"
