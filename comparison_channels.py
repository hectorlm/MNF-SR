
import os
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

def create_channel_comparison_figure(base_filename, edsr_folder, unet_folder, ynet_folder, output_folder):
    """
    Creates a two-row comparison figure for a single base filename.
    Top row: LR, HR, and SR from all three models.
    Bottom row: The 4 channels of the U-Net input image.
    All images are rotated by 90 degrees.
    """
    try:
        # --- Image Paths ---
        # Top Row Paths
        edsr_lr_path = os.path.join(edsr_folder, f"{base_filename}_lr.png")
        edsr_hr_path = os.path.join(edsr_folder, f"{base_filename}_hr.png")
        edsr_sr_path = os.path.join(edsr_folder, f"{base_filename}_sr.png")
        unet_sr_path = os.path.join(unet_folder, f"{base_filename}_sr.png")
        ynet_sr_path = os.path.join(ynet_folder, f"{base_filename}_sr.png")

        # Bottom Row Path (U-Net multi-channel input)
        unet_lr_multichannel_path = os.path.join(unet_folder, f"{base_filename}_lr.png")

        # --- Load, Rotate, and Process Images ---
        # Top Row Images
        img_lr = np.rot90(imageio.imread(edsr_lr_path))
        img_hr = np.rot90(imageio.imread(edsr_hr_path))
        img_sr_edsr = np.rot90(imageio.imread(edsr_sr_path))
        
        # For U-Net and Y-Net SR, assume they might be multi-channel and take the first channel
        img_sr_unet_raw = imageio.imread(unet_sr_path)
        img_sr_unet = np.rot90(img_sr_unet_raw[..., 0] if img_sr_unet_raw.ndim == 3 else img_sr_unet_raw)
        
        img_sr_ynet_raw = imageio.imread(ynet_sr_path)
        img_sr_ynet = np.rot90(img_sr_ynet_raw[..., 0] if img_sr_ynet_raw.ndim == 3 else img_sr_ynet_raw)

        # Bottom Row Images (U-Net input channels)
        unet_lr_multichannel = imageio.imread(unet_lr_multichannel_path)
        if unet_lr_multichannel.ndim != 3 or unet_lr_multichannel.shape[-1] < 4:
            print(f"Skipping {base_filename}: U-Net input does not have at least 4 channels.")
            return
            
        unet_channels = [np.rot90(unet_lr_multichannel[..., i]) for i in range(4)]

        # --- Create Plot ---
        fig, axes = plt.subplots(2, 5, figsize=(25, 10))
        fig.suptitle(f'Detailed Comparison for {base_filename}', fontsize=20)

        # --- Top Row ---
        top_row_images = [img_lr, img_hr, img_sr_edsr, img_sr_unet, img_sr_ynet]
        top_row_titles = ["Low-Res (from EDSR)", "High-Res (from EDSR)", "EDSR SR", "U-NET SR", "Y-NET SR"]

        for i, (img, title) in enumerate(zip(top_row_images, top_row_titles)):
            axes[0, i].imshow(img, cmap='gray')
            axes[0, i].set_title(title)
            axes[0, i].axis('off')

        # --- Bottom Row ---
        bottom_row_titles = [f"U-NET Input Ch {i+1}" for i in range(4)]
        
        for i, (img, title) in enumerate(zip(unet_channels, bottom_row_titles)):
            axes[1, i].imshow(img, cmap='gray')
            axes[1, i].set_title(title)
            axes[1, i].axis('off')
            
        # Hide the unused subplot in the bottom row
        axes[1, 4].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        
        # --- Save Figure ---
        output_path = os.path.join(output_folder, f"channel_comparison_{base_filename}.png")
        plt.savefig(output_path)
        plt.close(fig)

        print(f"Successfully created channel comparison for {base_filename}")

    except FileNotFoundError as e:
        print(f"Skipping {base_filename} due to missing file: {e.filename}")
    except Exception as e:
        print(f"An error occurred while processing {base_filename}: {e}")

def main():
    # --- Configuration ---
    edsr_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/eval/runs/2025-09-11_13-21-02/predictions"
    unet_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/train/multiruns/2025-08-19_09-57-53/9/predictions"
    ynet_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/logs/train/multiruns/2025-08-15_17-54-18/11/predictions"
    output_folder = "/gpfs/home/demouh01/labspace/MNF_SR_hydra/comparison_results"

    # --- Find Common Files ---
    edsr_files = {f.replace('_sr.png', '').replace('_lr.png', '').replace('_hr.png', '') for f in os.listdir(edsr_folder)}
    unet_files = {f.replace('_sr.png', '').replace('_lr.png', '') for f in os.listdir(unet_folder)}
    ynet_files = {f.replace('_sr.png', '').replace('_lr.png', '') for f in os.listdir(ynet_folder)}

    common_base_filenames = sorted(list(edsr_files.intersection(unet_files, ynet_files)))
    
    if not common_base_filenames:
        print("No common files found across the prediction directories.")
        return

    # --- Filter for every 11th image ---
    files_to_process = common_base_filenames[::11]
    
    print(f"Found {len(common_base_filenames)} common files. Processing {len(files_to_process)} files (1 of every 11).")

    # --- Generate Comparisons ---
    for base_filename in files_to_process:
        create_channel_comparison_figure(base_filename, edsr_folder, unet_folder, ynet_folder, output_folder)

if __name__ == "__main__":
    main()
