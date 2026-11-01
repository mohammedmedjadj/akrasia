"""Step 1: download OULAD, verify size, save raw counts to results/data_counts.json."""
from akrasia.data import data_counts, download_oulad, save_json

if __name__ == "__main__":
    raw = download_oulad()
    print(f"OULAD in {raw}")
    counts = data_counts()
    p = save_json(counts, "results/data_counts.json")
    print(f"wrote {p}")
    for k, v in counts["tables"].items():
        print(f"  {k:20s} {v['rows']:>10,d} rows {v['bytes']:>12,d} bytes")
