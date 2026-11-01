"""Step 5: reproduce the Zhang & Ma (2024) n = 84 sample and the MUCD ~ ln k correlation.

Writes results/zm_sample.json (aggregate numbers only). The per-student parsed table is written to
data/raw/zhang_ma/derived/zm_sample.parquet (gitignored: the OSF project has no license, §3.2).
"""
from akrasia.config import path
from akrasia.data import save_json
from akrasia.validate_zm import ZM_DIR, reproduce_sample

if __name__ == "__main__":
    sample, report = reproduce_sample()
    out = path(ZM_DIR) / "derived"
    out.mkdir(parents=True, exist_ok=True)
    sample.write_parquet(out / "zm_sample.parquet")
    save_json(report, "results/zm_sample.json")
    for k, v in report.items():
        print(f"{k}: {v}")
