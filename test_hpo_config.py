#!/usr/bin/env python
"""
Test script to verify HPO configuration loads without errors.
This should catch any configuration issues before submitting to SLURM.
"""

import sys
from pathlib import Path

# Add src to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))

import hydra
from omegaconf import DictConfig

@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def test_hpo_config(cfg: DictConfig) -> None:
    """Test function to verify HPO configuration"""
    
    print("✅ Configuration loaded successfully!")
    print(f"📊 Experiment: {cfg.experiment}")
    print(f"🔍 Optimized metric: {cfg.get('optimized_metric', 'N/A')}")
    
    # Test the Optuna storage function
    try:
        from utils.optuna_storage import get_journal_storage
        storage = get_journal_storage()
        print(f"✅ Optuna storage created successfully")
        print(f"📁 Storage type: {type(storage).__name__}")
    except Exception as e:
        print(f"❌ Optuna storage failed: {e}")
        return False
    
    print("🚀 HPO configuration test completed successfully!")
    return True

if __name__ == "__main__":
    test_hpo_config()
