"""SYNTHETIC customers and purchases with hidden behaviour types and deliberate defects."""
import numpy as np, pandas as pd
from config import RAW, SEED, CATEGORIES

rng = np.random.default_rng(SEED)
N = 5000
#            share, orders/month, monthly churn, discount propensity, price tilt
TYPES = [(.15, 1.10, .010, .25, 0.0),    # frequent loyalists
         (.13, 0.35, .020, .15, 1.6),    # big-ticket occasional
         (.22, 0.50, .030, .80, -0.6),   # discount seekers
         (.50, 0.20, .055, .25, 0.0)]    # light occasional
PRICES = {"Electronics": [59, 99, 199, 329], "Home": [45, 89, 149, 279], "Fashion": [29, 49, 69, 89],
          "Beauty": [24, 34, 55, 85], "Sports": [24, 54, 89, 139]}
products = pd.DataFrame([(f"{c[:3].upper()}-{i+1}", c, p) for c, ps in PRICES.items() for i, p in enumerate(ps)],
                        columns=["product_id", "category", "list_price"])

kind = rng.choice(4, N, p=[t[0] for t in TYPES])
age = np.clip(rng.normal(38, 12, N), 18, 75).round()
income = rng.choice(["Low", "Middle", "High"], N, p=[.3, .5, .2])
income = np.where((kind == 1) & (rng.random(N) < .5), "High", income)
start = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 900, N), "D")
customers = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(N)], "age": age,
    "gender": rng.choice(["Female", "Male", "Other"], N, p=[.52, .46, .02]),
    "region": rng.choice(["Northeast", "South", "Midwest", "West"], N, p=[.24, .31, .17, .28]),
    "income_band": income,
    "acquisition_channel": rng.choice(["Organic", "Paid Search", "Social", "Referral"], N, p=[.35, .3, .22, .13]),
    "signup_date": start.strftime("%Y-%m-%d")})

months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
season = np.array([1, .9, .95, .95, 1, .95, 1, 1, 1, 1.1, 1.4, 1.5])
rows, order_no = [], 0
for i in range(N):
    _, rate, churn, disc_p, tilt = TYPES[kind[i]]
    rate *= rng.gamma(4, .25)
    taste = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    if age[i] < 32: taste *= [1.3, .7, 1.5, 1.2, 1.1]
    if age[i] > 48: taste *= [.9, 1.6, .8, .9, .8]
    if kind[i] == 1: taste *= [2.5, 2.0, .5, .3, .8]
    taste = rng.dirichlet(taste * 2)
    boost = {"Low": -.3, "Middle": 0, "High": .5}[income[i]]
    first = True
    for m in months[months >= start[i].replace(day=1)]:
        n = rng.poisson(rate * season[m.month - 1])
        if first: n = max(n, 1)
        for _ in range(n):
            lo = max(m, start[i])
            span = (m + pd.offsets.MonthEnd(0) - lo).days + 1
            day = lo + pd.Timedelta(days=int(rng.integers(0, span)))
            order_no += 1
            for _ in range(1 + rng.poisson(.45)):
                cat = CATEGORIES[rng.choice(5, p=taste)]
                w = np.exp((tilt + boost) * np.arange(4) * .6); w /= w.sum()
                price = PRICES[cat][rng.choice(4, p=w)]
                d = rng.choice([.1, .2, .3]) if rng.random() < disc_p else 0
                rows.append((f"O{order_no:07d}", customers.customer_id[i], day.strftime("%Y-%m-%d"),
                             f"{cat[:3].upper()}-{PRICES[cat].index(price)+1}", cat,
                             int(rng.choice([1, 2, 3], p=[.8, .15, .05])), float(price), float(d)))
        first = False
        if rng.random() < churn: break
lines = pd.DataFrame(rows, columns="order_id customer_id order_date product_id category quantity unit_price discount".split())
lines.insert(0, "line_id", np.arange(1, len(lines) + 1))

# ---------- defects ----------
pick = lambda df, f: rng.choice(df.index, int(len(df) * f), replace=False)
customers["age"] = customers.age.astype("Int64")
customers.loc[pick(customers, .06), "age"] = pd.NA
customers.loc[pick(customers, .006), "age"] = 0
customers.loc[pick(customers, .004), "age"] = 150
customers.loc[pick(customers, .08), "income_band"] = np.nan
i = pick(customers, .10); customers.loc[i, "gender"] = customers.loc[i, "gender"].str[0]
i = pick(customers, .05); customers.loc[i, "gender"] = customers.loc[i, "gender"].str.lower()
customers.loc[pick(customers, .03), "gender"] = np.nan
lines.loc[pick(lines, .012), "unit_price"] = np.nan
i = pick(lines, .10); lines.loc[i, "category"] = lines.loc[i, "category"].str.upper()
i = pick(lines, .08); lines.loc[i, "order_date"] = pd.to_datetime(lines.loc[i, "order_date"]).dt.strftime("%d-%b-%Y")
lines.loc[pick(lines, .002), "quantity"] *= -1
dup = lambda df, f: pd.concat([df, df.loc[pick(df, f)]]).sample(frac=1, random_state=1)
dup(customers, .02).to_csv(RAW / "customers.csv", index=False)
dup(lines, .01).to_csv(RAW / "purchases.csv", index=False)
products.to_csv(RAW / "products.csv", index=False)
print(f"{len(customers):,} customers, {order_no:,} orders, {len(lines):,} lines")
