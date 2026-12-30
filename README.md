# Customer segmentation and purchase prediction

**All data is synthetic** (seeded generator with hidden behaviour types and deliberate defects).

## Start here
`notebooks/customer_analysis.ipynb` is already executed: open it to read the whole analysis.

## Rebuild
```
pip install -r requirements.txt
python src/generate_data.py      # skip when using real data
python src/pipeline.py           # clean, features, segments, models, scores
python src/build_notebook.py
python tests/test_pipeline.py
```

## Outputs
| File | Content |
|---|---|
| `outputs/customer_scores.csv` | Segment, purchase probability, expected spend and action per customer |
| `outputs/segment_summary.csv` | Segment profile, action and success measure |
| `outputs/test_*.csv`, `validation_*.csv` | Model metrics |
| `outputs/figures/` | Charts |

## Design choices
- Out-of-time validation: models are chosen on one quarter and reported on a later one.
- Features are computed in SQL as of a cutoff date; a test proves later data cannot change them.
- Missing demographics are imputed inside the model pipeline, fitted on training data only.
- Segment names are assigned by rules on each cluster's profile. Re-read them after any data change.

## Limits
- Predictions predict purchase, not the effect of a campaign. Use a random holdout group.
- Scores are as of 31 Dec 2025 (Jan-Mar 2026 window). Refresh the data and cutoffs before real use.
- Demographics should be checked for fairness before being used to target offers.

## Using real data
Match the columns in `data/raw/`, then update the dates and categories in `src/config.py` and `sql/features.sql`.
