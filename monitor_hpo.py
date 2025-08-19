#!/usr/bin/env python3
"""
Quick monitor for ongoing HPO sweep.
Usage: python monitor_hpo.py <path_to_multirun_directory> [--study-name <name>]

The script will auto-detect the study name if only one study exists in the journal.
If multiple studies are found, you must specify --study-name.
"""

import argparse
import os
import time
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

def auto_detect_study_name(storage_path: str):
    """Auto-detect study name from the journal file."""
    if not os.path.exists(storage_path):
        return None
    
    try:
        # Try to extract study name from the journal file directly
        with open(storage_path, 'r') as f:
            lines = f.readlines()
            study_names = set()
            for line in lines:
                if '"study_name":' in line:
                    # Extract study name from JSON line
                    import json
                    try:
                        data = json.loads(line.strip())
                        if 'study_name' in data:
                            study_names.add(data['study_name'])
                    except:
                        continue
            
            study_names = list(study_names)
            if len(study_names) == 1:
                return study_names[0]
            elif len(study_names) > 1:
                print(f"Multiple studies found: {study_names}")
                print("Please specify --study-name to select which one to monitor")
                return None
            else:
                return None
    except Exception as e:
        print(f"Error auto-detecting study name: {e}")
        return None

def monitor_study(multirun_dir: str, study_name: str = None, refresh_interval: int = 30):
    """Monitor the study progress in real-time."""
    storage_path = os.path.join(multirun_dir, "optuna_journal.log")
    
    print(f"🔍 Monitoring HPO progress from: {multirun_dir}")
    print(f"📁 Journal file: {storage_path}")
    print(f"🔄 Refresh interval: {refresh_interval} seconds")
    print("Press Ctrl+C to stop monitoring\n")
    
    # Auto-detect study name if not provided
    if study_name is None:
        if os.path.exists(storage_path):
            detected_name = auto_detect_study_name(storage_path)
            if detected_name:
                study_name = detected_name
                print(f"📊 Auto-detected study name: {study_name}\n")
            else:
                print("❌ Could not auto-detect study name. Please specify --study-name")
                return
        else:
            # Use fallback for common names when file doesn't exist yet
            study_name = "ynet_hpo"  # Default fallback
    
    try:
        while True:
            if os.path.exists(storage_path):
                try:
                    storage = JournalStorage(JournalFileBackend(storage_path))
                    study = optuna.load_study(study_name=study_name, storage=storage)
                    
                    # Get basic statistics
                    trials = study.trials
                    completed_trials = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
                    running_trials = [t for t in trials if t.state == optuna.trial.TrialState.RUNNING]
                    failed_trials = [t for t in trials if t.state == optuna.trial.TrialState.FAIL]
                    
                    # Clear screen and show status
                    os.system('clear' if os.name == 'posix' else 'cls')
                    
                    print("🏆 HYPERPARAMETER OPTIMIZATION MONITOR")
                    print("=" * 50)
                    print(f"⏰ Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
                    print(f"📊 Total trials: {len(trials)}")
                    print(f"✅ Completed: {len(completed_trials)}")
                    print(f"🔄 Running: {len(running_trials)}")
                    print(f"❌ Failed: {len(failed_trials)}")
                    
                    if completed_trials:
                        best_trial = study.best_trial
                        print(f"\n🎯 BEST RESULT SO FAR:")
                        print(f"   Trial #{best_trial.number}")
                        print(f"   Loss: {best_trial.value:.6f}")
                        print(f"   Parameters:")
                        for key, value in best_trial.params.items():
                            print(f"     {key}: {value}")
                        
                        # Show recent trials
                        print(f"\n📈 RECENT TRIALS:")
                        recent_trials = sorted(completed_trials, key=lambda x: x.number)[-5:]
                        for trial in recent_trials:
                            status = "🟢" if trial == best_trial else "⚪"
                            print(f"   {status} Trial #{trial.number}: {trial.value:.6f}")
                    
                    if running_trials:
                        print(f"\n🔄 CURRENTLY RUNNING:")
                        for trial in running_trials:
                            print(f"   Trial #{trial.number}: {trial.params}")
                    
                    if failed_trials:
                        print(f"\n❌ RECENT FAILURES:")
                        recent_failures = sorted(failed_trials, key=lambda x: x.number)[-3:]
                        for trial in recent_failures:
                            print(f"   Trial #{trial.number}: {trial.params}")
                    
                except Exception as e:
                    print(f"Error loading study: {e}")
            else:
                print("⏳ Waiting for optimization to start...")
                print(f"Looking for: {storage_path}")
            
            print(f"\n⏱️  Next update in {refresh_interval} seconds...")
            time.sleep(refresh_interval)
            
    except KeyboardInterrupt:
        print("\n\n👋 Monitoring stopped by user")

def main():
    parser = argparse.ArgumentParser(description='Monitor ongoing HPO sweep')
    parser.add_argument('multirun_dir', help='Path to the Hydra multirun output directory')
    parser.add_argument('--study-name', default=None, help='Name of the Optuna study (auto-detected if not specified)')
    parser.add_argument('--interval', type=int, default=30, help='Refresh interval in seconds')
    
    args = parser.parse_args()
    
    monitor_study(args.multirun_dir, args.study_name, args.interval)

if __name__ == "__main__":
    main()
