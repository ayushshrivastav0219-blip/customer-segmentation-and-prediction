"""Run: python tests/test_pipeline.py  (after python src/pipeline.py)"""
import sys, sqlite3
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features, model
from config import CLEAN, TRAIN_CUTOFFS, VALID_CUTOFF, TEST_CUTOFF, HORIZON_DAYS

def test_no_future_data_in_features():
    cutoff = VALID_CUTOFF
    full = features.snapshot(features.connect(), cutoff)
    con = features.connect()
    con.execute("DELETE FROM purchases WHERE order_date > ?", (cutoff,))
    past_only = features.snapshot(con, cutoff)
    pd.testing.assert_frame_equal(full[model.FEATURES], past_only[model.FEATURES])

def test_label_windows_do_not_overlap_next_stage():
    end = lambda c: pd.Timestamp(c) + pd.Timedelta(days=HORIZON_DAYS)
    assert all(end(c) <= pd.Timestamp(VALID_CUTOFF) for c in TRAIN_CUTOFFS)
    assert end(VALID_CUTOFF) <= pd.Timestamp(TEST_CUTOFF)

def test_clean_data_integrity():
    c, l = pd.read_csv(CLEAN / "customers.csv"), pd.read_csv(CLEAN / "purchases.csv")
    assert c.customer_id.is_unique and l.line_id.is_unique
    assert l.customer_id.isin(c.customer_id).all()
    assert (l.quantity > 0).all() and l.unit_price.notna().all()
    assert c.age.dropna().between(16, 100).all()

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
