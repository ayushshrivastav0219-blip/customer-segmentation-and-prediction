"""Run the whole analysis: python src/pipeline.py"""
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd
import clean_data, features, segment, model
from config import *

PLAYBOOK = {
    "Loyal high-value": ("Protect: early access and loyalty tier, no blanket discounts", "Retention rate"),
    "Active deal seekers": ("Time-limited offers on high-margin lines; cap discount depth", "Margin per customer"),
    "Dormant big-basket": ("Personal win-back led by new arrivals in their category", "Reactivation rate"),
    "Lapsed deal seekers": ("Include only in seasonal sale emails; no paid retargeting", "Reactivation at positive margin"),
    "Lapsed low-basket": ("One low-cost win-back email, then suppress", "Reactivation rate"),
    "Active light buyers": ("Onboarding series and second-order incentive", "Second purchase within 90 days")}


def main():
    clean_data.run()
    con = features.connect()
    train = pd.concat([features.snapshot(con, c) for c in TRAIN_CUTOFFS])
    valid, test, now = [features.snapshot(con, c) for c in (VALID_CUTOFF, TEST_CUTOFF, SCORE_CUTOFF)]
    seg, diag, k = segment.run(now)
    m = model.run(train, valid, test)

    # Final models learn from every labelled snapshot, then score today's customers
    labelled = pd.concat([train, valid, test])
    clf = model.pipe(model.CLASSIFIERS[m["best_c"]]()).fit(labelled[model.FEATURES], labelled.will_buy)
    reg = model.pipe(model.REGRESSORS[m["best_r"]]()).fit(labelled[model.FEATURES], labelled.future_spend)
    s = now[["customer_id", "recency_days", "frequency", "monetary", "avg_order_value", "discount_share"]].copy()
    s = s.rename(columns={"monetary": "historical_value"})
    s["segment"] = seg
    cats = [f"share_{c.lower()}" for c in CATEGORIES]
    s["favourite_category"] = now[cats].idxmax(axis=1).str.replace("share_", "").str.title()
    s["p_buy_90d"] = clf.predict_proba(now[model.FEATURES])[:, 1]
    s["expected_spend_90d"] = reg.predict(now[model.FEATURES]).clip(0)
    s["recommended_action"] = s.segment.map(lambda g: PLAYBOOK[g][0])
    valuable = s.historical_value >= s.historical_value.quantile(.8)
    s["high_value_at_risk"] = valuable & (s.p_buy_90d < .5)
    s.round(3).to_csv(OUT / "customer_scores.csv", index=False)

    summary = s.groupby("segment").agg(
        customers=("customer_id", "size"), historical_value=("historical_value", "sum"),
        median_orders=("frequency", "median"), median_aov=("avg_order_value", "median"),
        median_recency_days=("recency_days", "median"), discount_share=("discount_share", "median"),
        avg_p_buy=("p_buy_90d", "mean"), expected_spend_90d=("expected_spend_90d", "sum"),
        top_category=("favourite_category", lambda x: x.mode()[0]), at_risk=("high_value_at_risk", "sum"))
    summary["share_of_customers"] = summary.customers / summary.customers.sum()
    summary["share_of_value"] = summary.historical_value / summary.historical_value.sum()
    summary["action"] = [PLAYBOOK[g][0] for g in summary.index]
    summary["success_measure"] = [PLAYBOOK[g][1] for g in summary.index]
    summary = summary.sort_values("historical_value", ascending=False)
    summary.round(3).to_csv(OUT / "segment_summary.csv")
    return dict(k=k, diag=diag, m=m, scores=s, summary=summary,
                rows=dict(train=len(train), valid=len(valid), test=len(test), scored=len(now)))

if __name__ == "__main__":
    r = main()
    m = r["m"]
    pd.set_option("display.width", 250)
    print("k =", r["k"]); print(r["diag"].round(3).to_string(index=False)); print(r["rows"])
    for n in ["val_c", "val_r", "test_c", "test_r"]:
        print(f"\n{n}\n{m[n].round(3).to_string(index=False)}")
    print("best", m["best_c"], m["best_r"], "thr", round(m["threshold"], 3))
    print("ablation", m["ablation"], "base rates", m["base_rates"])
    print(m["importance"].head(6).round(4)); print(m["lift"].round(3))
    print(r["summary"].drop(columns=["action", "success_measure"]).round(2).T.to_string())
    print("at risk", int(r["scores"].high_value_at_risk.sum()), r["scores"].loc[r["scores"].high_value_at_risk, "historical_value"].sum())
