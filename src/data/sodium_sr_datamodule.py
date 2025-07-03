import os
from typing import Any, Dict, Optional
from pathlib import Path
import pickle

import torch
import numpy as np
import h5py
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset


class SodiumSRDataset(Dataset):
    """Custom dataset for Sodium Super Resolution data."""
    
    def __init__(self, data_path: str, cache_path: str):
        self.data_path = data_path
        Path(cache_path).mkdir(parents=True, exist_ok=True)
        self.cache_path = Path(cache_path) / 'dataset_cache.pkl'
        self.file_list = os.listdir(self.data_path)

        if os.path.exists(self.cache_path):
            with open(self.cache_path, 'rb') as fc:
                cached_data = pickle.load(fc)
                self.inputs, self.outputs, self.filenames = cached_data
        else:
            self.inputs = []
            self.outputs = []
            self.filenames = []
            for data_file in self.file_list:
                with h5py.File(os.path.join(self.data_path, data_file), 'r') as f:
                    inp = np.maximum(0, f['lr'][:])
                    if inp.shape.__len__() != 3:
                        inp = inp[None, ...]
                    out = np.maximum(0, f['hr'][:][None, ...])
                    conc_inp = torch.tensor(inp, dtype=torch.float32) / (inp.max() + np.finfo(np.float32).eps)
                    conc_out = torch.tensor(out, dtype=torch.float32) / (out.max() + np.finfo(np.float32).eps)
                    self.inputs.append(conc_inp)
                    self.outputs.append(conc_out)
                    self.filenames.append(data_file)

            self.inputs = torch.stack(self.inputs, dim=-1)
            self.outputs = torch.stack(self.outputs, dim=-1)

            cached_data = (self.inputs, self.outputs, self.filenames)
            with open(self.cache_path, 'wb') as f:
                pickle.dump(cached_data, f)

    def __len__(self):
        return self.inputs.shape[-1]

    def __getitem__(self, idx):
        x = self.inputs[..., idx]
        y = self.outputs[..., idx]
        filename = self.filenames[idx]
        return x, y, filename


class SodiumSRDataModule(LightningDataModule):
    """`LightningDataModule` for the Sodium Super Resolution dataset.

    This dataset contains low-resolution and high-resolution sodium MRI images 
    for super-resolution tasks. The data is stored in HDF5 format with 'lr' 
    (low-resolution) and 'hr' (high-resolution) keys. The dataset is already
    split into separate train, val, and test folders.

    A `LightningDataModule` implements 7 key methods:

    ```python
        def prepare_data(self):
        # Things to do on 1 GPU/TPU (not on every GPU/TPU in DDP).
        # Download data, pre-process, split, save to disk, etc...

        def setup(self, stage):
        # Things to do on every process in DDP.
        # Load data, set variables, etc...

        def train_dataloader(self):
        # return train dataloader

        def val_dataloader(self):
        # return validation dataloader

        def test_dataloader(self):
        # return test dataloader

        def predict_dataloader(self):
        # return predict dataloader

        def teardown(self, stage):
        # Called on every process in DDP.
        # Clean up after fit or test.
    ```

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://lightning.ai/docs/pytorch/latest/data/datamodule.html
    """

    def __init__(
        self,
        batch_size: int = 8,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        """Initialize a `SodiumSRDataModule`.

        :param batch_size: The batch size. Defaults to `8`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        # Static paths as requested
        self.data_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/SodiumSR")
        self.cache_dir = os.path.expanduser("~/labspace/MNF_SR_hydra/data/SodiumSR/cache")
        
        # Separate paths for train/val/test
        self.train_data_path = os.path.join(self.data_dir, "train")
        self.val_data_path = os.path.join(self.data_dir, "val") 
        self.test_data_path = os.path.join(self.data_dir, "test")
        
        self.train_cache_path = os.path.join(self.cache_dir, "train")
        self.val_cache_path = os.path.join(self.cache_dir, "val")
        self.test_cache_path = os.path.join(self.cache_dir, "test")

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    def prepare_data(self) -> None:
        """Check if data directories exist and are accessible. Lightning ensures that 
        `self.prepare_data()` is called only within a single process on CPU, so you can 
        safely add your downloading logic within. In case of multi-node training, the 
        execution of this hook depends upon `self.prepare_data_per_node()`.

        Do not use it to assign state (self.x = y).
        """
        # Check if main data directory exists
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Check if train/val/test subdirectories exist and have data (either raw or cached)
        for split_name, split_path, cache_path in [
            ("train", self.train_data_path, self.train_cache_path), 
            ("val", self.val_data_path, self.val_cache_path), 
            ("test", self.test_data_path, self.test_cache_path)
        ]:
            if not os.path.exists(split_path):
                raise FileNotFoundError(f"{split_name} directory not found: {split_path}")
            
            # Check if raw data directory has files
            raw_has_data = os.path.exists(split_path) and len(os.listdir(split_path)) > 0
            
            # Check if cache directory has data
            cache_has_data = (os.path.exists(cache_path) and 
                            os.path.exists(os.path.join(cache_path, 'dataset_cache.pkl')))
            
            # Raise error only if both raw and cache are empty/missing
            if not raw_has_data and not cache_has_data:
                raise ValueError(f"{split_name} directory has no data and no cache found. "
                            f"Raw path: {split_path}, Cache path: {cache_path}")

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and
        `trainer.predict()`, so be careful not to execute things like random split twice! Also, it is called after
        `self.prepare_data()` and there is a barrier in between which ensures that all the processes proceed to
        `self.setup()` once the data is prepared and available for use.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        # Load datasets for each split from their respective folders
        if stage == "fit" or stage is None:
            if self.data_train is None:
                self.data_train = SodiumSRDataset(self.train_data_path, self.train_cache_path)
            if self.data_val is None:
                self.data_val = SodiumSRDataset(self.val_data_path, self.val_cache_path)
        
        if stage == "validate" or stage is None:
            if self.data_val is None:
                self.data_val = SodiumSRDataset(self.val_data_path, self.val_cache_path)
        
        if stage == "test" or stage is None:
            if self.data_test is None:
                self.data_test = SodiumSRDataset(self.test_data_path, self.test_cache_path)
        
        if stage == "predict" or stage is None:
            if self.data_test is None:
                self.data_test = SodiumSRDataset(self.test_data_path, self.test_cache_path)

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.

        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule
        `state_dict()`.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass


if __name__ == "__main__":
    _ = SodiumSRDataModule()
