import json
import math
import os
from collections.abc import Callable, Iterator
from typing import Any

import h5py
import hdf5plugin  # noqa: F401, registers the lz4 filter
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

PREPROCESS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "part_d0": np.tanh,
    "part_dz": np.tanh,
    "part_d0_err": lambda v: np.clip(v, 0.0, 1.0),
    "part_dz_err": lambda v: np.clip(v, 0.0, 1.0),
}


class JetClassDataset(Dataset):
    """Jets from the virtual JetClass file, zero-padded to max_len particles.

    Parameters
    ----------
    vds_path : str or os.PathLike
        Path to the virtual .hdf5 file.
    features : list of str
        Particle features to return.
    max_len : int, optional
        Number of particles per jet. Jets with more are cut, jets with fewer are zero-padded, by default 40.
    preprocess : bool, optional
        Apply the transforms from PREPROCESS to the real particles (padding stays 0), by default True.
    dtype : torch.dtype, optional
        Data type of the returned particle features, e.g. torch.bfloat16 or torch.float16 for training with lower
        precision, by default torch.float32.

    Attributes
    ----------
    offsets : np.ndarray
        Global offsets of shape (n_jets + 1,).
    y : np.ndarray
        Jet labels of shape (n_jets,), from 0 to 9.
    w : np.ndarray
        Jet weights of shape (n_jets,), float32.
    meta : dict
        Metadata with column names and the label map.

    """

    def __init__(
        self,
        vds_path: str | os.PathLike,
        features: list[str],
        max_len: int = 40,
        preprocess: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.vds_path = vds_path
        self.features = features
        self.max_len = max_len
        self.preprocess = preprocess
        self.dtype = dtype

        with h5py.File(vds_path, "r") as f:
            self.offsets: np.ndarray = f["part_culens"][:]  # small, kept in RAM for indexing
            self.y: np.ndarray = f["events"].fields("y")[:]  # labels, one int per jet
            self.w: np.ndarray = f["events"].fields("w")[:].astype(np.float32)  # weights, one float per jet
            self.meta: dict[str, Any] = json.loads(f["metadata"][()])

        self.part: h5py.Dataset | None = None  # opened lazily, separately in each worker
        self.pid: int | None = None

    def _read(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.part is None or self.pid != os.getpid():
            self.part = h5py.File(self.vds_path, "r", rdcc_nbytes=0)["part"]
            self.pid = os.getpid()

        offsets = self.offsets[start : stop + 1]
        part = self.part[offsets[0] : offsets[-1]]  # particles of consecutive jets are consecutive: one read

        n = np.minimum(np.diff(offsets), self.max_len)  # particles kept per jet
        mask = np.arange(self.max_len) < n[:, None]  # (B, max_len)

        jet_start = offsets[:-1] - offsets[0]  # (B,)
        rows = jet_start[:, None] + np.arange(self.max_len)  # (B, max_len)
        rows = rows[mask]

        x = np.zeros((stop - start, self.max_len, len(self.features)), dtype=np.float32)
        for j, name in enumerate(self.features):
            values = part[name][rows]
            if self.preprocess and name in PREPROCESS:
                values = PREPROCESS[name](values)
            x[mask, j] = values

        y = torch.from_numpy(self.y[start:stop].astype(np.int64))
        w = torch.from_numpy(self.w[start:stop].copy())

        # preprocessing is done in float32, only the result is cast to dtype
        return torch.from_numpy(x).to(self.dtype), torch.from_numpy(mask), y, w

    def __getitem__(self, idx: int | slice) -> tuple[torch.Tensor, torch.Tensor, Any, Any]:
        """One jet for an int, or a whole batch of consecutive jets for a slice."""
        if isinstance(idx, slice):
            start, stop, _ = idx.indices(len(self))
            # x (B, max_len, n_features), mask (B, max_len), y (B,) int64 and w (B,) float32
            return self._read(start, stop)

        x, mask, _, _ = self._read(idx, idx + 1)
        # x (max_len, n_features), mask (max_len,), y int and w np.float32
        return x[0], mask[0], int(self.y[idx]), self.w[idx]

    def __len__(self) -> int:
        return len(self.y)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["part"] = None  # h5py handles can't be pickled, workers open their own
        return state


class RandomBatchSampler(Sampler):
    """Yields slices of batch_size consecutive jets, in random order if shuffle.

    Parameters
    ----------
    dataset : JetClassDataset
        Dataset to sample from.
    batch_size : int
        Number of jets in a batch.
    shuffle : bool, optional
        Shuffle the order of the batches every epoch, by default False.
    drop_last : bool, optional
        Drop the last incomplete batch, by default False.

    """

    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool = False, drop_last: bool = False) -> None:
        self.n_jets = len(dataset)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_jets // self.batch_size

        return math.ceil(self.n_jets / self.batch_size)

    def __iter__(self) -> Iterator[slice]:
        if self.shuffle:
            batch_ids = torch.randperm(len(self))
        else:
            batch_ids = torch.arange(len(self))

        for batch_id in batch_ids.tolist():
            start = batch_id * self.batch_size
            stop = min(start + self.batch_size, self.n_jets)  # the last batch can be shorter
            yield slice(start, stop)
