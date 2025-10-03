
import os
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

def create_comparison_figure(base_filename, edsr_folder, unet_folder, ynet_folder, output_folder):
    """
    Creates a comparison figure for a single base filename, with images rotated 90 degrees.
    """
    try:
        # --- Load Images ---
        edsr_lr_path = os.path.join(edsr_folder, f"{base_filename}_lr.png")
        edsr_hr_path = os.path.join(edsr_folder, f"{base_filename}_hr.png")
        edsr_sr_path = os.path.join(edsr_folder, f"{base_filename}_sr.png")
        unet_sr_path = os.path.join(unet_folder, f"{base_filename}_sr.png")
        ynet_sr_path = os.path.join(ynet_folder, f"{base_filename}_sr.png")

        # Read and rotate images
        img_lr = np.rot90(imageio.imread(edsr_lr_path))
        img_hr = np.rot90(imageio.imread(edsr_hr_path))
        img_sr_edsr = np.rot90(imageio.imread(edsr_sr_path))
        img_sr_unet = np.rot90(imageio.imread(unet_sr_path))
        img_sr_ynet = np.rot90(imageio.imread(ynet_sr_path))

        # --- Create Plot ---
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        fig.suptitle(f'', fontsize=16)

        # Low-Resolution
        axes[0].imshow(img_lr, cmap='gray')
        axes[0].set_title("Low-Res", fontsize=16)
        axes[0].axis('off')

        # High-Resolution
        axes[1].imshow(img_hr, cmap='gray')
        axes[1].set_title("High-Res", fontsize=16)
        axes[1].axis('off')

        # EDSR Super-Resolution
        axes[2].imshow(img_sr_edsr, cmap='gray')
        axes[2].set_title("EDSR Super-Res", fontsize=16)
        axes[2].axis('off')

        # U-NET Super-Resolution
        axes[3].imshow(img_sr_unet, cmap='gray')
        axes[3].set_title("U-NET Super-Res", fontsize=16)
        axes[3].axis('off')

        # Y-NET Super-Resolution
        axes[4].imshow(img_sr_ynet, cmap='gray')
        axes[4].set_title("Y-NET Super-Res", fontsize=16)
        axes[4].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # --- Save Figure ---
        output_path = os.path.join(output_folder, f"comparison_{base_filename}.png")
        plt.savefig(output_path)
        plt.close(fig)

        print(f"Successfully created comparison for {base_filename}")

    except FileNotFoundError as e:
        print(f"Skipping {base_filename} due to missing file: {e.filename}")
    except Exception as e:
        print(f"An error occurred while processing {base_filename}: {e}")

def main():
    # --- Configuration ---
    edsr_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/eval/runs/2025-09-11_13-21-02/predictions"
    unet_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/train/multiruns/2025-08-19_09-57-53/9/predictions"
    # ynet_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/train/multiruns/2025-08-15_17-54-18/11/predictions"
    ynet_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/train/runs/2025-08-22_16-29-02/predictions"
    output_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/comparison_results"

    # --- Find Common Files ---
    edsr_files = {f.replace('_sr.png', '').replace('_lr.png', '').replace('_hr.png', '') for f in os.listdir(edsr_folder)}
    unet_files = {f.replace('_sr.png', '') for f in os.listdir(unet_folder)}
    ynet_files = {f.replace('_sr.png', '') for f in os.listdir(ynet_folder)}

    common_base_filenames = sorted(list(edsr_files.intersection(unet_files, ynet_files)))
    
    if not common_base_filenames:
        print("No common files found across the prediction directories.")
        return

    # --- Filter for every 11th image ---
    files_to_process = common_base_filenames[::11]
    
    print(f"Found {len(common_base_filenames)} common files. Processing {len(files_to_process)} files (1 of every 11).")

    # --- Generate Comparisons ---
    for base_filename in files_to_process:
        create_comparison_figure(base_filename, edsr_folder, unet_folder, ynet_folder, output_folder)

if __name__ == "__main__":
    main()
