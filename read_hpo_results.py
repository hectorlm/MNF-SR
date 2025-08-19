import argparse
import os
import optuna
import pandas as pd
from optuna.storages import JournalStorage, JournalFileStorage

def analyze_hpo_results(hydra_multirun_dir: str):
    """
    Loads an Optuna study from JournalStorage within a Hydra multirun directory,
    prints the best trial, and saves all trials to a CSV file.

    Args:
        hydra_multirun_dir (str): The path to the Hydra multirun output directory
                                 (e.g., 'multirun/2025-08-14/12-34-56').
    """
    storage_dir = os.path.join(hydra_multirun_dir, "optuna_journal.log")
    study_name = "ynet_hpo"  # The study name defined in your config

    if not os.path.exists(storage_dir):
        print(f"Error: Storage directory not found at '{storage_dir}'")
        print("Please provide the correct path to your Hydra multirun output directory.")
        return

    print(f"Loading study '{study_name}' from: {storage_dir}")

    # Use JournalStorage with JournalFileStorage to load the results
    storage = JournalStorage(JournalFileStorage(storage_dir))
    
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        print(f"Error: Study '{study_name}' not found in the storage.")
        print("Please make sure the study_name in this script matches the one in your YAML config.")
        return

    print(f"Successfully loaded study with {len(study.trials)} trials.")

    # --- Print Best Trial ---
    best_trial = study.best_trial
    print("\n--- Best Trial ---")
    print(f"Value (Loss): {best_trial.value:.6f}")
    print("Params: ")
    for key, value in best_trial.params.items():
        print(f"  {key}: {value}")

    # --- Save all trials to CSV ---
    df = study.trials_dataframe()
    output_csv_path = os.path.join(hydra_multirun_dir, "hpo_results.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"\nSaved all trial data to: {output_csv_path}")
    
    # You can now open hpo_results.csv in Excel, a text editor, or load it
    # with pandas to see the parameters and results for every run.
    print("\nCSV Columns include:")
    for col in df.columns:
        print(f"- {col}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze Optuna HPO results from a Hydra multirun directory."
    )
    parser.add_argument(
        "hydra_multirun_dir",
        type=str,
        help="Path to the Hydra multirun output directory containing the 'optuna_journal.log'.",
    )
    args = parser.parse_args()
    analyze_hpo_results(args.hydra_multirun_dir)
