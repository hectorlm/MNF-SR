#!/bin/bash
# Script to backup job logs and hydra logs with timestamp

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_DIR="${HOME}/labspace/MNF_SR_hydra/logs_backup_${TIMESTAMP}"

echo "Creating backup directory: ${BACKUP_DIR}"
mkdir -p "${BACKUP_DIR}"

# Copy joblogs folder
echo "Backing up joblogs..."
cp -r "${HOME}/labspace/MNF_SR_hydra/joblogs" "${BACKUP_DIR}/"

# Copy logs folder (hydra logs)
echo "Backing up logs (hydra)..."
cp -r "${HOME}/labspace/MNF_SR_hydra/logs" "${BACKUP_DIR}/"

# Create archive
echo "Creating tar.gz archive..."
cd "${HOME}/labspace/MNF_SR_hydra"
tar -czf "logs_backup_${TIMESTAMP}.tar.gz" "logs_backup_${TIMESTAMP}"

echo "✅ Backup complete!"
echo "   Directory: ${BACKUP_DIR}"
echo "   Archive: ${HOME}/labspace/MNF_SR_hydra/logs_backup_${TIMESTAMP}.tar.gz"
echo ""
echo "To extract later: tar -xzf logs_backup_${TIMESTAMP}.tar.gz"

# Optionally remove the directory after archiving (uncomment if desired)
# rm -rf "${BACKUP_DIR}"
# echo "Directory removed, archive kept."
