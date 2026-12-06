import json
import os
from collections.abc import Callable
from typing import Any

import h5py
import hdf5plugin  # noqa: F401, registers the lz4 filter
import numpy as np
import torch
from torch.utils.data import Dataset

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

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int, np.float32]:
        if self.part is None or self.pid != os.getpid():
            self.part = h5py.File(self.vds_path, "r")["part"]
            self.pid = os.getpid()

        part = self.part[self.offsets[i] : self.offsets[i + 1]][: self.max_len]  # only this jet is read
        n = len(part)

        x = np.zeros((self.max_len, len(self.features)), dtype=np.float32)
        for j, name in enumerate(self.features):
            values = part[name]
            if self.preprocess and name in PREPROCESS:
                values = PREPROCESS[name](values)
            x[:n, j] = values

        mask = np.arange(self.max_len) < n

        # preprocessing is done in float32, only the result is cast to dtype
        return torch.from_numpy(x).to(self.dtype), torch.from_numpy(mask), int(self.y[i]), self.w[i]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["part"] = None  # h5py handles can't be pickled, workers open their own
        return state
