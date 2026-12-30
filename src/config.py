from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN, OUT, FIG = ROOT / "data/raw", ROOT / "data/clean", ROOT / "outputs", ROOT / "outputs/figures"
for p in (RAW, CLEAN, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
SEED = 42
HORIZON_DAYS = 90
# Out-of-time design: every label window ends before the next stage's cutoff
TRAIN_CUTOFFS = ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"]
VALID_CUTOFF = "2025-06-30"
TEST_CUTOFF = "2025-09-30"
SCORE_CUTOFF = "2025-12-31"
CATEGORIES = ["Electronics", "Home", "Fashion", "Beauty", "Sports"]
