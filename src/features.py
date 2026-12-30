import sqlite3
import pandas as pd
from config import CLEAN, ROOT, HORIZON_DAYS

def connect():
    con = sqlite3.connect(":memory:")
    for name in ["customers", "purchases"]:
        pd.read_csv(CLEAN / f"{name}.csv").to_sql(name, con, index=False)
    return con

def snapshot(con, cutoff):
    df = pd.read_sql((ROOT / "sql/features.sql").read_text(), con,
                     params={"cutoff": cutoff, "horizon": HORIZON_DAYS})
    cats = ["gender", "region", "income_band", "acquisition_channel"]
    df[cats] = df[cats].astype(object).where(df[cats].notna(), float("nan"))
    df["age"] = pd.to_numeric(df.age)
    return df
