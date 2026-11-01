"""Step 2: download the Zhang & Ma (2024) OSF data into data/raw/zhang_ma/ (gitignored, not committed)."""
from akrasia.config import path
from akrasia.zm_download import download_all

if __name__ == "__main__":
    files = download_all(path("data/raw/zhang_ma"))
    print(f"{len(files)} files downloaded/verified in data/raw/zhang_ma")
