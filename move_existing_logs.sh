#!/bin/bash
# Script to move existing joblogs/*.log files to their corresponding Hydra output directories

cd ~/labspace/MNF_SR_hydra

echo "Moving existing log files to their corresponding experiment folders..."
echo "=================================================================="

moved_count=0
failed_count=0

# Process all .log files in joblogs directory
for log_file in joblogs/*.log; do
    if [ -f "$log_file" ]; then
        echo ""
        echo "Processing: $log_file"
        
        # Extract the Hydra output directory from the log file
        # Strip ANSI color codes and extract the path
        HYDRA_DIR=$(grep "Output dir:" "$log_file" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | sed 's/.*Output dir: *//' | tr -d '[:space:]')
        
        if [ -n "$HYDRA_DIR" ] && [ -d "$HYDRA_DIR" ]; then
            # Extract job ID from log filename
            log_basename=$(basename "$log_file")
            
            # Try to find corresponding .out file
            # Pattern: MNF_SR_single_JOBID.out or similar
            job_id=$(echo "$log_basename" | grep -oP '\d+' | tail -1)
            out_file=$(find joblogs/ -name "*${job_id}.out" 2>/dev/null | head -1)
            
            # Move log file
            echo "  Moving $log_file to $HYDRA_DIR/"
            mv "$log_file" "$HYDRA_DIR/"
            
            # Move corresponding .out file if found
            if [ -f "$out_file" ]; then
                echo "  Moving $out_file to $HYDRA_DIR/"
                mv "$out_file" "$HYDRA_DIR/"
            fi
            
            ((moved_count++))
            echo "  ✅ Success"
        else
            echo "  ⚠️  Could not find Hydra directory: $HYDRA_DIR"
            ((failed_count++))
        fi
    fi
done

echo ""
echo "=================================================================="
echo "Summary:"
echo "  Moved: $moved_count log file(s)"
echo "  Failed: $failed_count log file(s)"
echo "=================================================================="
