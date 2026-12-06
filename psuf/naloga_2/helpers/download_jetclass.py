import argparse
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://cernbox.cern.ch/remote.php/dav/public-files/SY5JGvwEpGdumDe"
FILE_NAMES = [f"p{i}.hdf5" for i in range(1024, 2048)]
DATA_DIR = Path(__file__).parents[1] / "data"


def _download_file(fname: Path, chunk_size: int) -> None:
    """Downloads one file to fname via a temporary .part file, renamed only when complete."""
    tmp = fname.with_name(fname.name + ".part")

    with requests.get(f"{BASE_URL}/{fname.name}", stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as file:
            file.writelines(resp.iter_content(chunk_size=chunk_size))

    tmp.rename(fname)


def download_jetclass(
    percent: float = 100.0,
    data_dir: str | Path = DATA_DIR,
    n_workers: int = 8,
    chunk_size: int = 1024 * 1024,
    file_names: list[str] | None = None,
) -> list[Path]:
    """Downloads JetClass files p1024.hdf5 to p2047.hdf5 from CERNBox to data_dir.

    Parameters
    ----------
    percent : float, optional
        Percent of all 1024 files to download, starting from the first one, by default 100. Ignored if file_names
        is given.
    data_dir : str or Path, optional
        Download directory (created if missing), by default psuf/naloga_2/data.
    n_workers : int, optional
        Number of files downloaded in parallel, by default 8.
    chunk_size : int, optional
        Chunk size for downloading in bytes, by default 1 MiB.
    file_names : list of str, optional
        Names of the files to download, e.g. ["p1024.hdf5", "p1025.hdf5"], by default None (use percent).

    Returns
    -------
    list of Path
        Paths to the requested files.

    """
    if file_names is None:
        if not 0 < percent <= 100:
            raise ValueError(f"percent must be in (0, 100], got {percent}!")

        n_files = math.ceil(len(FILE_NAMES) * percent / 100)
        file_names = FILE_NAMES[:n_files]
    else:
        unknown = [name for name in file_names if name not in FILE_NAMES]
        if unknown:
            raise ValueError(f"Unknown file names {unknown}, expected names from p1024.hdf5 to p2047.hdf5!")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    fnames = [data_dir / name for name in file_names]
    missing = [f for f in fnames if not f.is_file()]

    print(f"{len(fnames) - len(missing)}/{len(fnames)} files already in {data_dir}, downloading {len(missing)}...")

    executor = ThreadPoolExecutor(max_workers=n_workers)
    try:
        futures = [executor.submit(_download_file, fname, chunk_size) for fname in missing]
        for future in tqdm(as_completed(futures), total=len(futures), desc="jetclass", unit="file"):
            future.result()
    finally:
        # on error or Ctrl+C drop the queued downloads instead of finishing them first
        executor.shutdown(wait=True, cancel_futures=True)

    return fnames


def download_test_jetclass(
    data_dir: str | Path = DATA_DIR,
    n_workers: int = 8,
    chunk_size: int = 1024 * 1024,
) -> list[Path]:
    """Downloads the last 10 % of the JetClass files, the test set of the pretrained model."""
    n_test = math.ceil(len(FILE_NAMES) * 0.1)
    return download_jetclass(
        data_dir=data_dir,
        n_workers=n_workers,
        chunk_size=chunk_size,
        file_names=FILE_NAMES[-n_test:],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download JetClass .hdf5 files from CERNBox.")
    parser.add_argument("-p", "--percent", type=float, default=100.0, help="percent of files to download")
    parser.add_argument("-d", "--data-dir", type=Path, default=DATA_DIR, help="download directory")
    parser.add_argument("-j", "--n-workers", type=int, default=8, help="number of parallel downloads")
    args = parser.parse_args()

    download_jetclass(args.percent, args.data_dir, args.n_workers)
