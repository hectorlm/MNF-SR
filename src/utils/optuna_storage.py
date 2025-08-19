# src/utils/optuna_storage.py
import os
from pathlib import Path
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


def get_journal_storage(output_dir: str = None):
    """
    Returns a JournalStorage instance for Optuna.
    
    Args:
        output_dir: The directory where to store the journal log.
                   If None, creates a timestamped fallback directory.
    """
    if output_dir is not None:
        # Use the provided output directory (from Hydra interpolation)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
        log_file_path = output_path / "optuna_journal.log"
        print(f"✅ Optuna journal will be stored in multirun directory: {log_file_path}")
    else:
        # Fallback: create a timestamped directory
        project_root = Path("/gpfs/home/demouh01/labspace/MNF_SR_hydra")
        multiruns_dir = project_root / "logs" / "train" / "multiruns"
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = multiruns_dir / f"optuna_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        log_file_path = output_dir / "optuna_journal.log"
        print(f"⚠️ Using fallback directory: {log_file_path}")
    
    # Create the actual storage
    storage = JournalStorage(JournalFileBackend(str(log_file_path)))
    return storage
