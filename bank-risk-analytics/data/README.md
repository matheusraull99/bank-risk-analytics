# Data directory

Files in this directory are **not committed to git** — they are generated locally.

## Regenerate

```bash
python src/etl/generate_data.py        # raw CSVs
python src/credit_risk/pd_model.py     # PD model + IFRS 9 staging artifacts
python src/fraud/fraud_detection.py    # fraud model artifact
```

## Why not in git?

- `data/raw/*.csv` — large (~250 MB) and reproducible from a fixed seed
- `data/processed/*.joblib` — trained model artifacts; rebuilt by CI
- `data/processed/*.csv` — derived scoring outputs; rebuilt with the models
