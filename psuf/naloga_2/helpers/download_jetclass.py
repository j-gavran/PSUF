import argparse
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

BASE_URL = "https://cernbox.cern.ch/remote.php/dav/public-files/SY5JGvwEpGdumDe"
FILE_NAMES = [f"p{i}.hdf5" for i in range(1024, 2048)]
DATA_DIR = Path(__file__).parents[1] / "data"


def _download_file(fname, chunk_size):
    """Downloads one file to fname via a temporary .part file, renamed only when complete."""
    tmp = fname.with_name(fname.name + ".part")

    with requests.get(f"{BASE_URL}/{fname.name}", stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as file:
            file.writelines(resp.iter_content(chunk_size=chunk_size))

    tmp.rename(fname)


def download_jetclass(percent=100.0, data_dir=DATA_DIR, n_workers=8, chunk_size=1024 * 1024):
    """Downloads JetClass files p1024.hdf5 to p2047.hdf5 from CERNBox to data_dir.

    Parameters
    ----------
    percent : float, optional
        Percent of all 1024 files to download, by default 100.
    data_dir : str or Path, optional
        Download directory (created if missing), by default psuf/naloga_2/data.
    n_workers : int, optional
        Number of files downloaded in parallel, by default 8.
    chunk_size : int, optional
        Chunk size for downloading in bytes, by default 1 MiB.

    Returns
    -------
    list of Path
        Paths to the requested files.

    """
    if not 0 < percent <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent}!")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    n_files = math.ceil(len(FILE_NAMES) * percent / 100)
    fnames = [data_dir / name for name in FILE_NAMES[:n_files]]
    missing = [f for f in fnames if not f.is_file()]

    print(f"{n_files - len(missing)}/{n_files} files already in {data_dir}, downloading {len(missing)}...")

    executor = ThreadPoolExecutor(max_workers=n_workers)
    try:
        futures = [executor.submit(_download_file, fname, chunk_size) for fname in missing]
        for future in tqdm(as_completed(futures), total=len(futures), desc="jetclass", unit="file"):
            future.result()
    finally:
        # on error or Ctrl+C drop the queued downloads instead of finishing them first
        executor.shutdown(wait=True, cancel_futures=True)

    return fnames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download JetClass .hdf5 files from CERNBox.")
    parser.add_argument("-p", "--percent", type=float, default=100.0, help="percent of files to download")
    parser.add_argument("-d", "--data-dir", type=Path, default=DATA_DIR, help="download directory")
    parser.add_argument("-j", "--n-workers", type=int, default=8, help="number of parallel downloads")
    args = parser.parse_args()

    download_jetclass(args.percent, args.data_dir, args.n_workers)
