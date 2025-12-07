"""
Custom batch samplers for efficient data loading.
"""

import math
import torch
from torch.utils.data import Sampler
from typing import Iterator, Sized


class PaddedRandomSampler(Sampler):
    """
    Sampler that pads the dataset to ensure all data is used when drop_last=True.
    
    If dataset size is not divisible by batch_size, this sampler will:
    1. Shuffle all indices
    2. Pad with randomly selected duplicate indices to fill the last batch
    
    Example:
        Dataset size: 62, Batch size: 32
        - Without padding: 2 batches, 30 samples dropped
        - With padding: 2 batches (32 + 32), last batch has 30 original + 2 duplicates
        
    The duplicates are drawn randomly, so with augmentation, they'll be different samples.
    """
    
    def __init__(self, data_source: Sized, batch_size: int, seed: int = 42):
        """
        Args:
            data_source: Dataset to sample from
            batch_size: Size of each batch
            seed: Random seed for reproducibility
        """
        self.data_source = data_source
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        
        # Calculate how many samples we need to have complete batches
        self.num_samples = len(self.data_source)
        self.num_batches = math.ceil(self.num_samples / self.batch_size)
        self.padded_num_samples = self.num_batches * self.batch_size
        self.num_padding = self.padded_num_samples - self.num_samples
        
    def __iter__(self) -> Iterator[int]:
        # Set seed for this epoch
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        
        # Shuffle all indices
        indices = torch.randperm(self.num_samples, generator=g).tolist()
        
        # If we need padding, randomly sample additional indices
        if self.num_padding > 0:
            # Randomly select indices to duplicate (with replacement)
            padding_indices = torch.randint(
                0, self.num_samples, 
                size=(self.num_padding,), 
                generator=g
            ).tolist()
            indices.extend(padding_indices)
        
        return iter(indices)
    
    def __len__(self) -> int:
        return self.padded_num_samples
    
    def set_epoch(self, epoch: int) -> None:
        """Set epoch for shuffling (called by Lightning automatically)."""
        self.epoch = epoch


class PaddedSequentialSampler(Sampler):
    """
    Sequential sampler that pads to ensure complete batches.
    Useful for validation/test sets.
    """
    
    def __init__(self, data_source: Sized, batch_size: int):
        self.data_source = data_source
        self.batch_size = batch_size
        
        self.num_samples = len(self.data_source)
        self.num_batches = math.ceil(self.num_samples / self.batch_size)
        self.padded_num_samples = self.num_batches * self.batch_size
        self.num_padding = self.padded_num_samples - self.num_samples
    
    def __iter__(self) -> Iterator[int]:
        # Sequential indices
        indices = list(range(self.num_samples))
        
        # Pad with first few indices (deterministic)
        if self.num_padding > 0:
            padding_indices = list(range(self.num_padding))
            indices.extend(padding_indices)
        
        return iter(indices)
    
    def __len__(self) -> int:
        return self.padded_num_samples


if __name__ == "__main__":
    # Test the sampler
    class DummyDataset:
        def __len__(self):
            return 62
    
    dataset = DummyDataset()
    batch_size = 32
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Batch size: {batch_size}")
    print(f"Without padding: {len(dataset) // batch_size} batches, {len(dataset) % batch_size} samples dropped")
    
    sampler = PaddedRandomSampler(dataset, batch_size=batch_size, seed=42)
    print(f"\nWith PaddedRandomSampler:")
    print(f"  Total samples: {len(sampler)} (original: {len(dataset)}, padding: {sampler.num_padding})")
    print(f"  Num batches: {sampler.num_batches}")
    print(f"  Samples dropped: 0")
    
    # Show first epoch
    indices = list(sampler)
    print(f"\nFirst epoch indices (first 35): {indices[:35]}")
    print(f"Last batch indices: {indices[-batch_size:]}")
    print(f"  (Notice: last {sampler.num_padding} are random duplicates from first {len(dataset)} indices)")
    
    # Show second epoch (different shuffle)
    sampler.set_epoch(1)
    indices_epoch2 = list(sampler)
    print(f"\nSecond epoch indices (first 35): {indices_epoch2[:35]}")
    print(f"  (Different shuffle than epoch 1!)")
