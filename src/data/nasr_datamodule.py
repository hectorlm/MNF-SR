"""
NaSR DataModule for Sodium Super Resolution with multi-channel anatomical inputs.
Loads NIfTI files from 8 subjects with 4 input channels (rNa_lr, PD, T1, T2) and 1 target (rNa_hr).
Channel order: [rNa_lr, PD, T1, T2] - LR channel first, then HR anatomical channels.
"""

import os
from typing import Any, Dict, Optional, Tuple, List
from pathlib import Path
import pickle

import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .batch_sampler import PaddedRandomSampler


class NaSRDataset(Dataset):
    """Custom dataset for NaSR multi-channel sodium super-resolution data.
    
    Each sample consists of:
    - Input: 4 channels (rNa_lr, PD, T1, T2) of shape [4, H, W]
    - Target: 1 channel (rNa_hr) of shape [1, H, W]
    
    Channel order: [rNa_lr, PD, T1, T2] - LR channel first, then HR anatomical channels.
    The data is loaded from 3D NIfTI volumes (56x160x160) and split into 2D slices
    along the first dimension (56 slices per volume).
    """
    
    def __init__(
        self, 
        subject_ids: List[str],
        data_path: str, 
        cache_path: str,
        suffix: str = "_masked",
        augment: bool = False,
        seed: int = 42,
        filter_empty_slices: bool = True,
        empty_slice_threshold: float = 0.01,
        min_mean_intensity: float = 0.05,
        normalization_method: str = "normalize"
    ):
        """Initialize NaSR dataset.
        
        Args:
            subject_ids: List of subject IDs to include (e.g., ['Subj2', 'Subj3'])
            data_path: Path to the raw data directory containing subject folders
            cache_path: Path to cache processed data
            suffix: Suffix for the NIfTI files (_masked or _masked_norm)
            augment: Whether to apply data augmentation
            normalization_method: 'normalize' (min-max to [0,1]) or 'standardize' (z-score)
            seed: Random seed for reproducibility
            filter_empty_slices: Whether to filter out slices with little content
            empty_slice_threshold: Fraction of pixels that must be non-zero (default: 0.01 = 1%)
            min_mean_intensity: Minimum mean intensity in target for a slice to be kept (default: 0.05)
        """
        self.subject_ids = subject_ids
        self.data_path = data_path
        self.suffix = suffix
        self.augment = augment
        self.seed = seed
        self.filter_empty_slices = filter_empty_slices
        self.empty_slice_threshold = empty_slice_threshold
        self.min_mean_intensity = min_mean_intensity
        self.normalization_method = normalization_method
        
        if normalization_method not in ['normalize', 'standardize']:
            raise ValueError(f"normalization_method must be 'normalize' or 'standardize', got {normalization_method}")
        
        # Set random seed for reproducibility
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Create cache directory
        Path(cache_path).mkdir(parents=True, exist_ok=True)
        
        # Generate unique cache filename based on configuration
        # Use hash for subject list to avoid filename length issues with many subjects
        import hashlib
        subj_str_full = '_'.join(sorted(self.subject_ids))
        subj_hash = hashlib.md5(subj_str_full.encode()).hexdigest()[:8]
        num_subjects = len(self.subject_ids)
        filter_str = f"_filtered_{self.empty_slice_threshold:.3f}_{self.min_mean_intensity:.3f}" if self.filter_empty_slices else ""
        norm_str = f"_{self.normalization_method}"
        cache_filename = f"nasr_cache_{num_subjects}subj_{subj_hash}_{self.suffix}{filter_str}{norm_str}.pkl"
        self.cache_path = Path(cache_path) / cache_filename
        
        # Load or create dataset
        if os.path.exists(self.cache_path):
            print(f"Loading cached data from {self.cache_path}")
            with open(self.cache_path, 'rb') as fc:
                cached_data = pickle.load(fc)
                self.inputs, self.targets, self.metadata = cached_data
        else:
            print(f"Creating new dataset cache at {self.cache_path}")
            self._load_data()
            
            # Cache the data
            cached_data = (self.inputs, self.targets, self.metadata)
            with open(self.cache_path, 'wb') as f:
                pickle.dump(cached_data, f)
        
        print(f"Dataset loaded: {len(self)} samples from {len(subject_ids)} subjects")
        
    def _load_data(self):
        """Load NIfTI files from all subjects and extract 2D slices."""
        self.inputs = []
        self.targets = []
        self.metadata = []
        
        # Track filtering statistics
        total_slices = 0
        filtered_slices = 0
        
        # Define the input channel names and target
        # Order: rNa_lr first (LR channel), then PD, T1, T2 (HR anatomical channels)
        input_channels = ['rNa_lr', 'PD', 'T1', 'T2']
        target_channel = 'rNa_hr_registered'
        
        for subj_id in self.subject_ids:
            subj_path = os.path.join(self.data_path, subj_id)
            
            if not os.path.exists(subj_path):
                print(f"Warning: Subject {subj_id} not found at {subj_path}")
                continue
                
            # Load all input channels
            input_volumes = []
            for channel in input_channels:
                file_path = os.path.join(subj_path, f"{channel}{self.suffix}.nii")
                
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"Missing file: {file_path}")
                
                nii_img = nib.load(file_path)
                volume = nii_img.get_fdata()  # Shape: (56, 160, 160)
                
                # Clean NaNs and infinities BEFORE normalization/standardization
                volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Normalize or standardize each channel independently
                volume = self._process_volume(volume)
                input_volumes.append(volume)
            
            # Stack input channels: (4, 56, 160, 160)
            input_stack = np.stack(input_volumes, axis=0)
            
            # Load target channel
            target_path = os.path.join(subj_path, f"{target_channel}{self.suffix}.nii")
            if not os.path.exists(target_path):
                raise FileNotFoundError(f"Missing file: {target_path}")
            
            nii_target = nib.load(target_path)
            target_volume = nii_target.get_fdata()  # Shape: (56, 160, 160)
            
            # Clean NaNs and infinities BEFORE normalization/standardization
            target_volume = np.nan_to_num(target_volume, nan=0.0, posinf=0.0, neginf=0.0)
            
            target_volume = self._process_volume(target_volume)
            
            # Extract 2D slices along the first dimension
            num_slices = input_stack.shape[1]  # 56 slices
            
            for slice_idx in range(num_slices):
                total_slices += 1
                
                # Input: (4, 160, 160)
                input_slice = input_stack[:, slice_idx, :, :]
                # Target: (160, 160)
                target_slice = target_volume[slice_idx, :, :]
                
                # Filter empty or low-content slices
                if self.filter_empty_slices:
                    if not self._is_valid_slice(target_slice, input_slice):
                        filtered_slices += 1
                        continue
                
                # Convert to tensors
                input_tensor = torch.from_numpy(input_slice).float()
                target_tensor = torch.from_numpy(target_slice).float().unsqueeze(0)  # (1, 160, 160)
                
                self.inputs.append(input_tensor)
                self.targets.append(target_tensor)
                self.metadata.append({
                    'subject': subj_id,
                    'slice': slice_idx
                })
        
        # Print filtering statistics
        if self.filter_empty_slices:
            kept_slices = total_slices - filtered_slices
            filter_rate = (filtered_slices / total_slices * 100) if total_slices > 0 else 0
            print(f"Slice filtering: kept {kept_slices}/{total_slices} slices "
                  f"(filtered {filtered_slices} = {filter_rate:.1f}%)")
    
    def _is_valid_slice(self, target_slice: np.ndarray, input_slice: np.ndarray) -> bool:
        """Determine if a slice contains sufficient content for training.
        
        A slice is considered valid if:
        1. The target has sufficient non-zero pixels
        2. The target has sufficient mean intensity
        3. At least one input channel has sufficient content
        
        Args:
            target_slice: Target image (160, 160)
            input_slice: Input images (4, 160, 160)
        
        Returns:
            True if slice should be kept, False if it should be filtered
        """
        # Check 1: Non-zero pixel ratio in target
        non_zero_ratio = np.count_nonzero(target_slice > 0.01) / target_slice.size
        if non_zero_ratio < self.empty_slice_threshold:
            return False
        
        # Check 2: Mean intensity in target
        mean_intensity = target_slice.mean()
        if mean_intensity < self.min_mean_intensity:
            return False
        
        # Check 3: At least one input channel should have meaningful content
        # (Using rNa_lr channel - index 3 - as the primary indicator)
        rna_lr_mean = input_slice[3].mean()
        if rna_lr_mean < self.min_mean_intensity * 0.5:  # More lenient for input
            return False
        
        return True
    
    def _process_volume(self, volume: np.ndarray) -> np.ndarray:
        """
        Process volume using selected normalization method.
        
        NOTE: NaNs should be cleaned BEFORE calling this method.
        
        Args:
            volume: Input volume (assumed to have no NaNs)
            
        Returns:
            Processed volume
        """
        if self.normalization_method == 'normalize':
            # Division-by-max normalization (like SodiumSR) - preserves zero and relative intensities
            # This is better for medical imaging where background should stay at 0
            vmax = volume.max()
            if vmax > 1e-8:  # Avoid division by zero
                volume = volume / vmax
            else:
                # If max is zero (empty volume), keep as is
                volume = np.zeros_like(volume)
        
        elif self.normalization_method == 'standardize':
            # Z-score standardization: (x - mean) / std
            mean = volume.mean()
            std = volume.std()
            if std > 1e-8:  # Avoid division by zero
                volume = (volume - mean) / std
            else:
                # If std is zero (constant volume), center at 0
                volume = volume - mean
        
        return volume
    
    def _normalize_volume(self, volume: np.ndarray) -> np.ndarray:
        """
        Deprecated: Use _process_volume instead.
        Kept for backwards compatibility.
        """
        return self._process_volume(volume)
    
    def _augment_sample(self, input_img: torch.Tensor, target_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply data augmentation to input and target images.
        
        Augmentations:
        - Random horizontal flip
        - Random vertical flip
        - Random 90-degree rotations
        - Random Gaussian noise (input only)
        - Random brightness/contrast adjustments (input only)
        """
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            input_img = torch.flip(input_img, dims=[2])
            target_img = torch.flip(target_img, dims=[2])
        
        # Random vertical flip
        if torch.rand(1) > 0.5:
            input_img = torch.flip(input_img, dims=[1])
            target_img = torch.flip(target_img, dims=[1])
        
        # Random rotation (continuous angle from -180 to 180 degrees)
        if torch.rand(1) > 0.5:
            angle = (torch.rand(1).item() - 0.5) * 360  # Random angle in [-180, 180]
            # Convert to radians
            angle_rad = angle * 3.14159265 / 180.0
            
            # Apply rotation using affine transformation
            # Need to add batch dimension for F.affine_grid
            cos_a = torch.cos(torch.tensor(angle_rad))
            sin_a = torch.sin(torch.tensor(angle_rad))
            
            # Rotation matrix
            theta = torch.tensor([[cos_a, -sin_a, 0],
                                   [sin_a, cos_a, 0]], dtype=torch.float32)
            
            # Apply to input (multi-channel)
            grid_input = F.affine_grid(theta.unsqueeze(0), input_img.unsqueeze(0).size(), align_corners=False)
            input_img = F.grid_sample(input_img.unsqueeze(0), grid_input, align_corners=False, mode='bilinear').squeeze(0)
            
            # Apply to target (single channel)
            grid_target = F.affine_grid(theta.unsqueeze(0), target_img.unsqueeze(0).size(), align_corners=False)
            target_img = F.grid_sample(target_img.unsqueeze(0), grid_target, align_corners=False, mode='bilinear').squeeze(0)
        
        # Random Gaussian noise to input (not target)
        # if torch.rand(1) > 0.5:
        #     noise_std = torch.rand(1).item() * 0.02  # Up to 2% noise
        #     noise = torch.randn_like(input_img) * noise_std
        #     input_img = input_img + noise
        #     input_img = torch.clamp(input_img, 0, 1)
        
        # Random brightness adjustment to input
        # if torch.rand(1) > 0.5:
        #     brightness_factor = 0.8 + torch.rand(1).item() * 0.4  # [0.8, 1.2]
        #     input_img = input_img * brightness_factor
        #     input_img = torch.clamp(input_img, 0, 1)
        
        # Random contrast adjustment to input
        # if torch.rand(1) > 0.5:
        #     contrast_factor = 0.8 + torch.rand(1).item() * 0.4  # [0.8, 1.2]
        #     # Apply per-channel contrast adjustment
        #     for c in range(input_img.shape[0]):
        #         mean_val = input_img[c].mean()
        #         input_img[c] = (input_img[c] - mean_val) * contrast_factor + mean_val
        #     input_img = torch.clamp(input_img, 0, 1)
        
        return input_img, target_img
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        x = self.inputs[idx].clone()
        y = self.targets[idx].clone()
        
        if self.augment:
            # Set seed for reproducibility if needed, but allow randomness during training
            x, y = self._augment_sample(x, y)
        
        # Return tuple (input, target, metadata) for compatibility with SodiumSRLitModule
        return x, y, self.metadata[idx]


class NaSRDataModule(LightningDataModule):
    """LightningDataModule for the NaSR multi-channel sodium super-resolution dataset.
    
    This datamodule handles:
    - Loading NIfTI files from 8 subjects
    - 4 input channels: rNa_lr, PD, T1, T2 (in this order)
    - 1 target channel: rNa_hr
    - Hold-out test set: Subj1
    - Train/val split from remaining 7 subjects
    - Data augmentation for training set
    - 2D slice extraction from 3D volumes
    
    Channel order: [rNa_lr, PD, T1, T2] - LR channel first, then HR anatomical channels.
    
    Dataset structure:
        data_dir/
            Subj1/
                PD_masked.nii, PD_masked_norm.nii
                T1_masked.nii, T1_masked_norm.nii
                T2_masked.nii, T2_masked_norm.nii
                rNa_lr_masked.nii, rNa_lr_masked_norm.nii
                rNa_hr_registered_masked.nii, rNa_hr_registered_masked_norm.nii
            Subj2/
                ...
            ...
            Subj8/
                ...
    """
    
    def __init__(
        self,
        data_dir: str = "~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir: str = "~/labspace/MNF_SR_hydra/data/NaSR/cache",
        val_data_dir: Optional[str] = None,  # Optional separate directory for validation data
        test_data_dir: Optional[str] = None,  # Optional separate directory for test data
        suffix: str = "_masked",
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        val_subjects: Optional[List[str]] = None,
        augment_train: bool = True,
        seed: int = 42,
        filter_empty_slices: bool = True,
        empty_slice_threshold: float = 0.01,
        min_mean_intensity: float = 0.05,
        normalization_method: str = "standardize",
    ) -> None:
        """Initialize NaSRDataModule.
        
        Args:
            data_dir: Directory containing subject folders with NIfTI files (for train/val)
            cache_dir: Directory to cache processed datasets
            val_data_dir: Optional separate directory for validation data (defaults to data_dir)
            test_data_dir: Optional separate directory for test data (defaults to data_dir)
            suffix: Suffix for NIfTI files (_masked or _masked_norm)
            batch_size: Batch size for dataloaders
            num_workers: Number of workers for dataloaders
            pin_memory: Whether to pin memory for faster GPU transfer
            val_subjects: List of subject IDs for validation (default: ['Subj2', 'Subj3'])
            augment_train: Whether to apply augmentation to training data
            seed: Random seed for reproducibility
            filter_empty_slices: Whether to filter out slices with little content
            empty_slice_threshold: Fraction of pixels that must be non-zero (default: 0.01 = 1%)
            min_mean_intensity: Minimum mean intensity in target for a slice to be kept (default: 0.05)
            normalization_method: 'normalize' (min-max [0,1]) or 'standardize' (z-score) - default: 'standardize'
        """
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters(logger=False)
        
        # Expand paths
        self.data_dir = os.path.expanduser(data_dir)
        self.cache_dir = os.path.expanduser(cache_dir)
        # Use separate validation directory if provided, otherwise use same as training
        self.val_data_dir = os.path.expanduser(val_data_dir) if val_data_dir else self.data_dir
        # Use separate test directory if provided, otherwise use same as training
        self.test_data_dir = os.path.expanduser(test_data_dir) if test_data_dir else self.data_dir
        
        # Define subject splits
        self.test_subjects = ['Subj1']  # Hold-out test set
        
        # Default validation subjects (can be overridden)
        if val_subjects is None:
            self.val_subjects = ['Subj2', 'Subj3']
        else:
            self.val_subjects = val_subjects
        
        # Dynamically discover all subjects from the data directory  
        data_path = self.data_dir  # Already expanded above
        if os.path.exists(data_path):
            all_subjects = [d for d in os.listdir(data_path) 
                          if os.path.isdir(os.path.join(data_path, d)) 
                          and d.startswith('Subj')]
            all_subjects.sort()  # Ensure consistent ordering
        else:
            # Fallback to original subjects if directory doesn't exist
            all_subjects = [f'Subj{i}' for i in range(1, 9)]
        
        self.train_subjects = [
            s for s in all_subjects 
            if s not in self.test_subjects and s not in self.val_subjects
        ]
        
        print(f"Subject split:")
        print(f"  Train: {self.train_subjects}")
        print(f"  Val: {self.val_subjects}")
        print(f"  Test: {self.test_subjects}")
        
        # Initialize dataset placeholders
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        
        self.batch_size_per_device = batch_size
    
    def prepare_data(self) -> None:
        """Check if data directory exists and is accessible.
        
        This is called only on a single process, so it's safe to download data here.
        """
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}\n"
                f"Please ensure the NaSR dataset is available at this location."
            )
        
        # Check that all subjects exist
        all_subjects = [f'Subj{i}' for i in range(1, 9)]
        for subj_id in all_subjects:
            subj_path = os.path.join(self.data_dir, subj_id)
            if not os.path.exists(subj_path):
                print(f"Warning: Subject directory not found: {subj_path}")
    
    def setup(self, stage: Optional[str] = None) -> None:
        """Load data and set up datasets for each stage.
        
        Args:
            stage: Either 'fit', 'validate', 'test', or 'predict'
        """
        # Adjust batch size for multi-GPU training
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size
        
        # Load datasets for each split
        if stage == "fit" or stage is None:
            if self.data_train is None:
                self.data_train = NaSRDataset(
                    subject_ids=self.train_subjects,
                    data_path=self.data_dir,
                    cache_path=os.path.join(self.cache_dir, "train"),
                    suffix=self.hparams.suffix,
                    augment=self.hparams.augment_train,
                    seed=self.hparams.seed,
                    filter_empty_slices=self.hparams.filter_empty_slices,
                    empty_slice_threshold=self.hparams.empty_slice_threshold,
                    min_mean_intensity=self.hparams.min_mean_intensity,
                    normalization_method=self.hparams.normalization_method
                )
            
            if self.data_val is None:
                self.data_val = NaSRDataset(
                    subject_ids=self.val_subjects,
                    data_path=self.val_data_dir,  # Use separate validation directory
                    cache_path=os.path.join(self.cache_dir, "val"),
                    suffix=self.hparams.suffix,
                    augment=False,  # No augmentation for validation
                    seed=self.hparams.seed,
                    filter_empty_slices=self.hparams.filter_empty_slices,
                    empty_slice_threshold=self.hparams.empty_slice_threshold,
                    min_mean_intensity=self.hparams.min_mean_intensity,
                    normalization_method=self.hparams.normalization_method
                )
        
        if stage == "validate" or stage is None:
            if self.data_val is None:
                self.data_val = NaSRDataset(
                    subject_ids=self.val_subjects,
                    data_path=self.val_data_dir,  # Use separate validation directory
                    cache_path=os.path.join(self.cache_dir, "val"),
                    suffix=self.hparams.suffix,
                    augment=False,
                    seed=self.hparams.seed,
                    filter_empty_slices=self.hparams.filter_empty_slices,
                    empty_slice_threshold=self.hparams.empty_slice_threshold,
                    min_mean_intensity=self.hparams.min_mean_intensity,
                    normalization_method=self.hparams.normalization_method
                )
        
        if stage == "test" or stage is None:
            if self.data_test is None:
                self.data_test = NaSRDataset(
                    subject_ids=self.test_subjects,
                    data_path=self.test_data_dir,  # Use separate test directory
                    cache_path=os.path.join(self.cache_dir, "test"),
                    suffix=self.hparams.suffix,
                    augment=False,  # No augmentation for testing
                    seed=self.hparams.seed,
                    filter_empty_slices=self.hparams.filter_empty_slices,
                    empty_slice_threshold=self.hparams.empty_slice_threshold,
                    min_mean_intensity=self.hparams.min_mean_intensity,
                    normalization_method=self.hparams.normalization_method
                )
        
        if stage == "predict" or stage is None:
            # Use test data for prediction
            if self.data_test is None:
                self.data_test = NaSRDataset(
                    subject_ids=self.test_subjects,
                    data_path=self.test_data_dir,  # Use separate test directory
                    cache_path=os.path.join(self.cache_dir, "test"),
                    suffix=self.hparams.suffix,
                    augment=False,
                    seed=self.hparams.seed,
                    filter_empty_slices=self.hparams.filter_empty_slices,
                    empty_slice_threshold=self.hparams.empty_slice_threshold,
                    min_mean_intensity=self.hparams.min_mean_intensity,
                    normalization_method=self.hparams.normalization_method
                )
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function to handle metadata dictionaries.
        
        PyTorch's default collate tries to batch dictionaries by keys,
        but we want to keep metadata as a list of dicts.
        """
        # Separate the batch into inputs, targets, and metadata
        inputs = torch.stack([item[0] for item in batch])
        targets = torch.stack([item[1] for item in batch])
        metadata = [item[2] for item in batch]  # Keep as list of dicts
        
        return inputs, targets, metadata
    
    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.
        
        Uses PaddedRandomSampler to ensure all data is used by padding the last
        batch with randomly selected duplicate samples. Since augmentation is applied
        on-the-fly, these duplicates will be different augmented versions.
        """
        # Create custom sampler that pads to fill last batch
        sampler = PaddedRandomSampler(
            data_source=self.data_train,
            batch_size=self.batch_size_per_device,
            seed=self.hparams.seed
        )
        
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            sampler=sampler,  # Use custom sampler instead of shuffle
            drop_last=True,   # Now safe since sampler pads to batch_size multiple
            collate_fn=self.collate_fn,
        )
    
    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader."""
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )
    
    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader."""
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=self.collate_fn,
        )
    
    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after training/testing."""
        pass
    
    def state_dict(self) -> Dict[Any, Any]:
        """Return state dict for checkpointing."""
        return {}
    
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load state dict from checkpoint."""
        pass


if __name__ == "__main__":
    # Test the datamodule
    dm = NaSRDataModule(
        data_dir="~/labspace/MNF_SR_hydra/data/NaSR/raw",
        cache_dir="~/labspace/MNF_SR_hydra/data/NaSR/cache",
        suffix="_masked_norm",
        batch_size=8,
        num_workers=0,  # Set to 0 for testing
    )
    
    dm.prepare_data()
    dm.setup()
    
    # Test train dataloader
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    print(f"\nTrain batch:")
    print(f"  Input shape: {batch['input'].shape}")  # Should be [B, 4, 160, 160]
    print(f"  Target shape: {batch['target'].shape}")  # Should be [B, 1, 160, 160]
    print(f"  Metadata: {batch['metadata'][:2]}")
    
    # Test val dataloader
    val_loader = dm.val_dataloader()
    batch = next(iter(val_loader))
    print(f"\nVal batch:")
    print(f"  Input shape: {batch['input'].shape}")
    print(f"  Target shape: {batch['target'].shape}")
    
    # Test test dataloader
    test_loader = dm.test_dataloader()
    batch = next(iter(test_loader))
    print(f"\nTest batch:")
    print(f"  Input shape: {batch['input'].shape}")
    print(f"  Target shape: {batch['target'].shape}")
    print(f"  Metadata: {batch['metadata'][:2]}")
