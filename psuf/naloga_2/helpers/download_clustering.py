from pathlib import Path

import requests

DATA_DIR = Path(__file__).parents[1] / "data"
URLS = {
    "gauss.npy": "https://cernbox.cern.ch/remote.php/dav/public-files/HkMZjf3GKLGWd2D/gauss.npy",
    "h_bb_sorted.npy": "https://cernbox.cern.ch/remote.php/dav/public-files/av5UhwrIY79fWEK/h_bb_sorted.npy",
}


def download_clustering(data_dir: str | Path = DATA_DIR) -> dict[str, Path]:
    """Downloads gauss.npy and h_bb_sorted.npy to data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for name, url in URLS.items():
        fname = data_dir / name
        if not fname.is_file():
            print(f"downloading {name} ...")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            fname.write_bytes(resp.content)

    return {name: data_dir / name for name in URLS}


if __name__ == "__main__":
    download_clustering()
