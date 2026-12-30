"""Clean raw files. Missing demographics stay missing here: they are imputed inside the
model pipeline, fitted on training rows only, so no information leaks from the test period."""
import numpy as np, pandas as pd
from config import RAW, CLEAN, OUT, CATEGORIES

def run():
    log = []
    note = lambda t, issue, n, action: log.append((t, issue, int(n), action))
    def load(name, key):
        df = pd.read_csv(RAW / f"{name}.csv")
        n = len(df); df = df.drop_duplicates()
        note(name, "Exact duplicate rows", n - len(df), "Removed")
        assert df[key].is_unique, f"conflicting duplicate keys in {name}"
        return df.sort_values(key).reset_index(drop=True)
    c, p, l = load("customers", "customer_id"), load("products", "product_id"), load("purchases", "line_id")

    bad = c.age.notna() & ~c.age.between(16, 100)
    note("customers", "Impossible age (0 or 150)", bad.sum(), "Set to missing")
    c.loc[bad, "age"] = np.nan
    g = c.gender.str.strip().str.lower().map({"f": "Female", "female": "Female", "m": "Male", "male": "Male",
                                              "o": "Other", "other": "Other"})
    note("customers", "Inconsistent gender labels", (c.gender.notna() & (g != c.gender)).sum(), "Standardised")
    c["gender"] = g
    for col in ["age", "gender", "income_band"]:
        note("customers", f"Missing {col}", c[col].isna().sum(), "Kept; imputed inside model pipeline")

    cat = l.category.str.title()
    note("purchases", "Inconsistent category casing", (cat != l.category).sum(), "Standardised")
    l["category"] = cat
    iso = pd.to_datetime(l.order_date, format="%Y-%m-%d", errors="coerce")
    alt = pd.to_datetime(l.order_date, format="%d-%b-%Y", errors="coerce")
    note("purchases", "Mixed date formats", (iso.isna() & alt.notna()).sum(), "Converted to ISO dates")
    l["order_date"] = iso.fillna(alt).dt.strftime("%Y-%m-%d")
    miss = l.unit_price.isna()
    note("purchases", "Missing unit price", miss.sum(), "Filled from product list price")
    l["unit_price"] = l.unit_price.fillna(l.product_id.map(p.set_index("product_id").list_price))
    note("purchases", "Negative quantity", (l.quantity < 0).sum(), "Sign corrected")
    l["quantity"] = l.quantity.abs()
    l["net_amount"] = (l.quantity * l.unit_price * (1 - l.discount)).round(2)

    assert l.order_date.notna().all() and l.unit_price.notna().all()
    assert l.customer_id.isin(c.customer_id).all() and l.category.isin(CATEGORIES).all()
    c.to_csv(CLEAN / "customers.csv", index=False)
    p.to_csv(CLEAN / "products.csv", index=False)
    l.to_csv(CLEAN / "purchases.csv", index=False)
    log = pd.DataFrame(log, columns=["table", "issue", "rows_affected", "action"])
    log.to_csv(OUT / "data_quality_log.csv", index=False)
    return log

if __name__ == "__main__":
    print(run().to_string(index=False))
