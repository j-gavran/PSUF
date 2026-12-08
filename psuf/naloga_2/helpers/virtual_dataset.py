import os
from collections.abc import Iterable

import h5py
import hdf5plugin  # noqa: F401, registers the lz4 filter, also needed when reading the virtual file
import numpy as np


def make_virtual_dataset(file_names: Iterable[str | os.PathLike], vds_path: str | os.PathLike) -> str | os.PathLike:
    """Combines JetClass files into one virtual HDF5 file with the same datasets.

    Parameters
    ----------
    file_names : iterable of str or os.PathLike
        Paths to the source .hdf5 files. They are sorted, so jets are ordered by file name.
    vds_path : str or os.PathLike
        Path of the virtual .hdf5 file to create (overwritten if it exists). Source files are stored
        relative to it, so keep it in the same directory tree as the source files.

    Returns
    -------
    str or os.PathLike
        vds_path, for chaining.

    """
    file_names = sorted(os.fspath(f) for f in file_names)
    vds_dir = os.path.dirname(os.path.abspath(vds_path))

    n_events: list[int] = []
    n_part: list[int] = []
    offsets: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
    part_start = 0

    for fname in file_names:
        with h5py.File(fname, "r") as f:
            if not n_events:
                events_dtype, part_dtype = f["events"].dtype, f["part"].dtype
                metadata = f["metadata"][()]

            n_events.append(len(f["events"]))
            n_part.append(len(f["part"]))
            offsets.append(f["part_culens"][1:] + part_start)  # local -> global offsets
            part_start += n_part[-1]

    events_layout = h5py.VirtualLayout(shape=(sum(n_events),), dtype=events_dtype)
    part_layout = h5py.VirtualLayout(shape=(sum(n_part),), dtype=part_dtype)

    e_start, p_start = 0, 0
    for fname, n_e, n_p in zip(file_names, n_events, n_part):
        src = os.path.relpath(fname, vds_dir)  # path relative to the virtual file
        events_layout[e_start : e_start + n_e] = h5py.VirtualSource(src, "events", shape=(n_e,), dtype=events_dtype)
        part_layout[p_start : p_start + n_p] = h5py.VirtualSource(src, "part", shape=(n_p,), dtype=part_dtype)
        e_start += n_e
        p_start += n_p

    tmp_path = os.path.join(vds_dir, f".{os.path.basename(vds_path)}.tmp")
    with h5py.File(tmp_path, "w") as f:
        f.create_virtual_dataset("events", events_layout)
        f.create_virtual_dataset("part", part_layout)
        f["part_culens"] = np.concatenate(offsets)
        f["metadata"] = metadata

    os.replace(tmp_path, vds_path)

    return vds_path
