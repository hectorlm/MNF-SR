#!/usr/bin/env python3
"""
Comprehensive analysis tool for Optuna hyperparameter optimization results.
Usage: python analyze_hpo_results.py <path_to_multirun_directory> [--study-name <name>]

The script will auto-detect the study name if only one study exists in the journal.
If multiple studies are found, you must specify --study-name.
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

def load_optuna_study(multirun_dir: str, study_name: str = None):
    """Load the Optuna study from the multirun directory."""
    storage_path = os.path.join(multirun_dir, "optuna_journal.log")
    
    if not os.path.exists(storage_path):
        print(f"Error: Optuna journal not found at {storage_path}")
        return None
    
    storage = JournalStorage(JournalFileBackend(storage_path))
    
    # Auto-detect study name if not provided
    if study_name is None:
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
                if len(study_names) == 0:
                    print("Error: No studies found in the journal")
                    return None
                elif len(study_names) == 1:
                    study_name = study_names[0]
                    print(f"📊 Auto-detected study name: {study_name}")
                else:
                    print(f"Multiple studies found: {study_names}")
                    print("Please specify --study-name to select which one to analyze")
                    return None
        except Exception as e:
            print(f"Error auto-detecting study name: {e}")
            # Fallback: try common study names
            common_names = ["ynet_hpo", "unet_multichannel_hpo", "edsr_hpo"]
            for name in common_names:
                try:
                    study = optuna.load_study(study_name=name, storage=storage)
                    print(f"📊 Found study using fallback name: {name}")
                    return study
                except:
                    continue
            print("Could not auto-detect study name. Please specify --study-name")
            return None
    
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
        return study
    except Exception as e:
        print(f"Error loading study '{study_name}': {e}")
        return None

def analyze_optimization_progress(study, output_dir):
    """Create optimization progress plots."""
    print("📈 Creating optimization progress plots...")
    
    # Get trial data
    df = study.trials_dataframe()
    
    # 1. Optimization History Plot
    plt.figure(figsize=(12, 8))
    
    # Plot all trial values
    plt.subplot(2, 2, 1)
    plt.plot(df.number, df.value, 'o-', alpha=0.7, label='Trial values')
    
    # Plot best value so far
    best_values = df.value.cummin()
    plt.plot(df.number, best_values, 'r-', linewidth=2, label='Best so far')
    
    plt.xlabel('Trial Number')
    plt.ylabel('Validation Loss')
    plt.title('Optimization Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Parameter Distribution Over Time
    plt.subplot(2, 2, 2)
    param_cols = [col for col in df.columns if col.startswith('params_')]
    
    if 'params_model.net.chans' in df.columns:
        plt.scatter(df.number, df['params_model.net.chans'], 
                   c=df.value, cmap='viridis', alpha=0.7)
        plt.colorbar(label='Validation Loss')
        plt.xlabel('Trial Number')
        plt.ylabel('model.net.chans')
        plt.title('Parameter Exploration: Channels')
    
    # 3. Batch Size vs Loss
    plt.subplot(2, 2, 3)
    if 'params_data.batch_size' in df.columns:
        for batch_size in df['params_data.batch_size'].unique():
            mask = df['params_data.batch_size'] == batch_size
            plt.scatter(df[mask].number, df[mask].value, 
                       label=f'batch_size={batch_size}', alpha=0.7, s=50)
        plt.xlabel('Trial Number')
        plt.ylabel('Validation Loss')
        plt.title('Performance by Batch Size')
        plt.legend()
    
    # 4. Best Trial Information
    plt.subplot(2, 2, 4)
    plt.text(0.1, 0.8, f"Best Trial: #{study.best_trial.number}", 
             fontsize=14, fontweight='bold', transform=plt.gca().transAxes)
    plt.text(0.1, 0.7, f"Best Value: {study.best_value:.6f}", 
             fontsize=12, transform=plt.gca().transAxes)
    
    best_params_text = "Best Parameters:\n"
    for key, value in study.best_params.items():
        best_params_text += f"  {key}: {value}\n"
    
    plt.text(0.1, 0.5, best_params_text, fontsize=10, 
             transform=plt.gca().transAxes, verticalalignment='top')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'optimization_progress.png'), dpi=300, bbox_inches='tight')
    plt.close()

def analyze_parameter_importance(study, output_dir):
    """Analyze parameter importance and correlations."""
    print("🔍 Analyzing parameter importance...")
    
    df = study.trials_dataframe()
    
    # Filter completed trials only
    completed_df = df[df.state == 'COMPLETE'].copy()
    
    if len(completed_df) < 2:
        print("⚠️  Not enough completed trials for parameter importance analysis")
        return
    
    plt.figure(figsize=(15, 10))
    
    # 1. Parameter vs Performance scatter plots
    param_cols = [col for col in completed_df.columns if col.startswith('params_')]
    
    if len(param_cols) >= 2:
        # Create subplot grid
        n_params = len(param_cols)
        n_cols = min(3, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols
        
        for i, param_col in enumerate(param_cols):
            plt.subplot(n_rows, n_cols, i + 1)
            
            param_name = param_col.replace('params_', '')
            unique_values = completed_df[param_col].unique()
            
            # Box plot for categorical parameters
            if len(unique_values) <= 10:
                box_data = []
                labels = []
                for val in sorted(unique_values):
                    mask = completed_df[param_col] == val
                    box_data.append(completed_df[mask]['value'].values)
                    labels.append(f'{val}\n(n={mask.sum()})')
                
                plt.boxplot(box_data, labels=labels)
                plt.ylabel('Validation Loss')
                plt.title(f'{param_name}')
                plt.xticks(rotation=45)
            else:
                # Scatter plot for continuous parameters
                plt.scatter(completed_df[param_col], completed_df['value'], alpha=0.7)
                plt.xlabel(param_name)
                plt.ylabel('Validation Loss')
                plt.title(f'{param_name} vs Loss')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'parameter_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_results_summary(study, output_dir):
    """Create a comprehensive results summary."""
    print("📊 Creating results summary...")
    
    df = study.trials_dataframe()
    completed_df = df[df.state == 'COMPLETE'].copy()
    
    # Summary statistics
    summary = {
        'Total Trials': len(df),
        'Completed Trials': len(completed_df),
        'Failed Trials': len(df[df.state == 'FAIL']),
        'Running Trials': len(df[df.state == 'RUNNING']),
        'Best Value': study.best_value if len(completed_df) > 0 else 'N/A',
        'Best Trial Number': study.best_trial.number if len(completed_df) > 0 else 'N/A',
    }
    
    # Parameter summary
    param_summary = {}
    param_cols = [col for col in completed_df.columns if col.startswith('params_')]
    
    for param_col in param_cols:
        param_name = param_col.replace('params_', '')
        values = completed_df[param_col]
        param_summary[param_name] = {
            'unique_values': sorted(values.unique()),
            'most_common': values.mode().iloc[0] if len(values) > 0 else 'N/A',
            'best_value': study.best_params.get(param_name, 'N/A') if len(completed_df) > 0 else 'N/A'
        }
    
    # Save summary to file
    summary_text = "🏆 HYPERPARAMETER OPTIMIZATION RESULTS SUMMARY\n"
    summary_text += "=" * 60 + "\n\n"
    
    summary_text += "📈 OPTIMIZATION STATISTICS:\n"
    for key, value in summary.items():
        summary_text += f"  {key}: {value}\n"
    
    summary_text += f"\n🎯 BEST CONFIGURATION:\n"
    if len(completed_df) > 0:
        for param, value in study.best_params.items():
            summary_text += f"  {param}: {value}\n"
        summary_text += f"  → Validation Loss: {study.best_value:.6f}\n"
    else:
        summary_text += "  No completed trials yet.\n"
    
    summary_text += f"\n📊 PARAMETER ANALYSIS:\n"
    for param_name, info in param_summary.items():
        summary_text += f"  {param_name}:\n"
        summary_text += f"    Available values: {info['unique_values']}\n"
        summary_text += f"    Most frequently tried: {info['most_common']}\n"
        summary_text += f"    Best performing: {info['best_value']}\n"
    
    # Performance comparison table
    if len(completed_df) > 0:
        summary_text += f"\n🔍 TOP 5 PERFORMING CONFIGURATIONS:\n"
        top_trials = completed_df.nsmallest(min(5, len(completed_df)), 'value')
        
        for _, trial in top_trials.iterrows():
            summary_text += f"  Trial #{int(trial.number)}: Loss = {trial.value:.6f}\n"
            for param_col in param_cols:
                param_name = param_col.replace('params_', '')
                summary_text += f"    {param_name}: {trial[param_col]}\n"
            summary_text += "\n"
    
    # Save to file
    with open(os.path.join(output_dir, 'results_summary.txt'), 'w') as f:
        f.write(summary_text)
    
    # Also create CSV for further analysis
    completed_df.to_csv(os.path.join(output_dir, 'all_trials.csv'), index=False)
    
    print(summary_text)

def create_matlab_struct(study, output_dir):
    """Create a MATLAB-compatible struct file."""
    print("🔧 Creating MATLAB struct...")
    
    df = study.trials_dataframe()
    completed_df = df[df.state == 'COMPLETE'].copy()
    
    if len(completed_df) == 0:
        print("⚠️  No completed trials for MATLAB export")
        return
    
    # Create MATLAB script to load the data
    matlab_script = """% HPO Results Analysis
% Generated automatically from Optuna study

% Load the data
data = readtable('all_trials.csv');

% Extract key information
hpo_results = struct();
hpo_results.n_trials = height(data);
hpo_results.best_value = min(data.value);

% Find best trial
[~, best_idx] = min(data.value);
hpo_results.best_trial = data(best_idx, :);

% Parameter analysis
"""
    
    param_cols = [col for col in completed_df.columns if col.startswith('params_')]
    for param_col in param_cols:
        param_name = param_col.replace('params_', '').replace('.', '_')
        matlab_script += f"""
% {param_col}
hpo_results.{param_name}_values = data.{param_col};
hpo_results.{param_name}_unique = unique(data.{param_col});
"""
    
    matlab_script += """
% Performance statistics
hpo_results.loss_mean = mean(data.value);
hpo_results.loss_std = std(data.value);
hpo_results.loss_min = min(data.value);
hpo_results.loss_max = max(data.value);

% Display summary
fprintf('HPO Results Summary:\\n');
fprintf('Total trials: %d\\n', hpo_results.n_trials);
fprintf('Best loss: %.6f\\n', hpo_results.best_value);
fprintf('Mean loss: %.6f\\n', hpo_results.loss_mean);
fprintf('Std loss: %.6f\\n', hpo_results.loss_std);

% Save results
save('hpo_results.mat', 'hpo_results');
fprintf('Results saved to hpo_results.mat\\n');
"""
    
    with open(os.path.join(output_dir, 'analyze_results.m'), 'w') as f:
        f.write(matlab_script)

def main():
    parser = argparse.ArgumentParser(description='Analyze Optuna HPO results')
    parser.add_argument('multirun_dir', help='Path to the Hydra multirun output directory')
    parser.add_argument('--study-name', default=None, help='Name of the Optuna study (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.multirun_dir):
        print(f"Error: Directory {args.multirun_dir} does not exist")
        return
    
    print(f"🔍 Analyzing HPO results from: {args.multirun_dir}")
    
    # Load the study (auto-detect study name if not provided)
    study = load_optuna_study(args.multirun_dir, args.study_name)
    if study is None:
        return
    
    # Create output directory for analysis
    analysis_dir = os.path.join(args.multirun_dir, 'analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    
    # Perform analysis
    analyze_optimization_progress(study, analysis_dir)
    analyze_parameter_importance(study, analysis_dir)
    create_results_summary(study, analysis_dir)
    create_matlab_struct(study, analysis_dir)
    
    print(f"\n✅ Analysis complete! Results saved to: {analysis_dir}")
    print(f"📁 Generated files:")
    print(f"  - optimization_progress.png: Optimization history plots")
    print(f"  - parameter_analysis.png: Parameter importance analysis")
    print(f"  - results_summary.txt: Comprehensive text summary")
    print(f"  - all_trials.csv: All trial data in CSV format")
    print(f"  - analyze_results.m: MATLAB analysis script")

if __name__ == "__main__":
    main()
