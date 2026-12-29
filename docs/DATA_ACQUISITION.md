# Getting the Elliptic data

**Status: downloaded and verified on 2026-12-29.** See [the quality report](../reports/DATA_QUALITY.md) and [the provenance record](../reports/elliptic_provenance.json).

- Official source: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- Size on Kaggle: 697 MB, version 1, published 2019-07-31
- Licence: CC BY-NC-ND 4.0, checked on the Kaggle page on 2026-12-29

The licence allows non-commercial use with credit. You may convert the files for your own use, but you may not share a converted or modified copy. Keep the raw files, Parquet files and any table of per-transaction values out of Git.

## Before downloading

- At least 10 GB free on C:
- At least 5 GB free on the project drive
- At least 1.5 GB of free RAM (ingestion peaked at about 600 MB)

## Steps

1. Sign in to Kaggle in a browser and open the official page.
2. Choose Download, then save the zip directly to `data/raw/` in this project. Avoid the default Downloads folder if it is on a full drive.
3. Do not extract or rename the zip. Ingestion reads it directly and records its size and SHA-256 checksum.
4. Run ingestion, then the independent check:

```powershell
python scripts/ingest_elliptic.py "data/raw/archive.zip" --acquired YYYY-MM-DD
python scripts/verify_ingestion.py "data/raw/archive.zip"
```

Use the name of your zip and the date you downloaded it. The zip's SHA-256 should start with `70ed052c52002392`.

This method needs no Kaggle API token on this machine.
