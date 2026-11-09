"""Step 45: download the Hyndman & Bisin (2026) replication data (ResearchBox 3063, CC BY 4.0,
DOI 10.5281/zenodo.19901824) into data/raw/hyndman_bisin/ (gitignored) and extract the data archives.
Only data files are read afterwards (no code from the archive is executed)."""
import hashlib
import json
import urllib.request
import zipfile

from akrasia.config import path

RECORD = "https://zenodo.org/api/records/19901825"

if __name__ == "__main__":
    root = path("data/raw/hyndman_bisin")
    root.mkdir(parents=True, exist_ok=True)
    rec = json.loads(urllib.request.urlopen(RECORD, timeout=60).read())
    f = rec["files"][0]
    dest = root / f["key"]
    if not dest.exists() or dest.stat().st_size != f["size"]:
        urllib.request.urlretrieve(f["links"]["self"], dest)
    assert dest.stat().st_size == f["size"], "size mismatch"
    md5 = hashlib.md5(dest.read_bytes()).hexdigest()
    assert f.get("checksum", "md5:" + md5) == "md5:" + md5, "checksum mismatch"
    ex = root / "extracted"
    with zipfile.ZipFile(dest) as z:
        z.extractall(ex)
    for inner, sub in (("Other/Data-Main-Study.zip", "main"), ("Other/Data-Supplemental-Study.zip", "supp")):
        with zipfile.ZipFile(ex / inner) as z:
            z.extractall(ex / sub)
    print("ok", dest, f["size"], md5)
