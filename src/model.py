"""Predict (a) whether a customer buys in the next 90 days and (b) how much they spend."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             root_mean_squared_error, mean_absolute_error, r2_score, RocCurveDisplay,
                             ConfusionMatrixDisplay, precision_recall_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from config import OUT, FIG, SEED

DEMOG_NUM, DEMOG_CAT = ["age"], ["gender", "region", "income_band", "acquisition_channel"]
BEHAV = ["recency_days", "tenure_days", "frequency", "monetary", "avg_order_value", "orders_90d", "spend_90d",
         "orders_365d", "orders_per_month", "discount_share", "share_electronics", "share_home",
         "share_fashion", "share_beauty", "share_sports"]
FEATURES = BEHAV + DEMOG_NUM + DEMOG_CAT

def pipe(model, demographics=True):
    num = BEHAV + (DEMOG_NUM if demographics else [])
    steps = [("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                               ("scale", StandardScaler())]), num)]
    if demographics:
        steps.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), DEMOG_CAT))
    return Pipeline([("prep", ColumnTransformer(steps)), ("model", model)])

CLASSIFIERS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=2000, C=0.5),
    "Decision tree": lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=SEED),
    "Random forest": lambda: RandomForestClassifier(300, min_samples_leaf=25, random_state=SEED, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=200, random_state=SEED)}
REGRESSORS = {
    "Linear regression": lambda: LinearRegression(),
    "Decision tree": lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=100, random_state=SEED),
    "Random forest": lambda: RandomForestRegressor(300, min_samples_leaf=25, random_state=SEED, n_jobs=-1)}

def cls_metrics(y, p, t):
    yhat = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat), f1=f1_score(y, yhat), roc_auc=roc_auc_score(y, p))
def reg_metrics(y, p):
    return dict(rmse=root_mean_squared_error(y, p), mae=mean_absolute_error(y, p), r2=r2_score(y, p))

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return float(th[np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-9))[:-1])])

def run(train, valid, test):
    # 1. choose models and the decision threshold on the validation quarter only
    val_c, val_r, thr = [], [], {}
    for name, make in CLASSIFIERS.items():
        p = pipe(make()).fit(train[FEATURES], train.will_buy).predict_proba(valid[FEATURES])[:, 1]
        thr[name] = best_threshold(valid.will_buy, p)
        val_c.append(dict(model=name, **cls_metrics(valid.will_buy, p, thr[name])))
    for name, make in REGRESSORS.items():
        p = pipe(make()).fit(train[FEATURES], train.future_spend).predict(valid[FEATURES]).clip(0)
        val_r.append(dict(model=name, **reg_metrics(valid.future_spend, p)))
    val_c, val_r = pd.DataFrame(val_c), pd.DataFrame(val_r)
    best_c = val_c.loc[val_c.roc_auc.idxmax(), "model"]
    best_r = val_r.loc[val_r.rmse.idxmin(), "model"]
    # Do demographics add anything? (same model, validation quarter)
    ab = pipe(CLASSIFIERS[best_c](), demographics=False).fit(train[FEATURES], train.will_buy)
    ablation = dict(with_demographics=val_c.set_index("model").roc_auc[best_c],
                    behaviour_only=roc_auc_score(valid.will_buy, ab.predict_proba(valid[FEATURES])[:, 1]))

    # 2. refit on train + validation, then report once on the untouched test quarter
    full = pd.concat([train, valid])
    test_c, test_r, fitted = [], [], {}
    majority = int(full.will_buy.mean() >= .5)
    for name, base_p in [("Baseline: majority class", np.full(len(test), majority, float)),
                         ("Baseline: bought in last 90 days", (test.orders_90d > 0).astype(float).to_numpy())]:
        m = cls_metrics(test.will_buy, base_p, .5); test_c.append(dict(model=name, **m))
    for name, make in CLASSIFIERS.items():
        fitted[("c", name)] = m = pipe(make()).fit(full[FEATURES], full.will_buy)
        test_c.append(dict(model=name, **cls_metrics(test.will_buy, m.predict_proba(test[FEATURES])[:, 1], thr[name])))
    for name, base_p in [("Baseline: average spend", np.full(len(test), full.future_spend.mean())),
                         ("Baseline: repeat last 90 days", test.spend_90d.to_numpy())]:
        test_r.append(dict(model=name, **reg_metrics(test.future_spend, base_p)))
    for name, make in REGRESSORS.items():
        fitted[("r", name)] = m = pipe(make()).fit(full[FEATURES], full.future_spend)
        test_r.append(dict(model=name, **reg_metrics(test.future_spend, m.predict(test[FEATURES]).clip(0))))
    test_c, test_r = pd.DataFrame(test_c), pd.DataFrame(test_r)

    clf, reg = fitted[("c", best_c)], fitted[("r", best_r)]
    p = clf.predict_proba(test[FEATURES])[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(test.will_buy, p, ax=ax[0], name=best_c); ax[0].plot([0, 1], [0, 1], "--", c="grey")
    ax[0].set_title("ROC on test quarter")
    ConfusionMatrixDisplay.from_predictions(test.will_buy, p >= thr[best_c], ax=ax[1], display_labels=["No buy", "Buy"], colorbar=False, cmap="Blues")
    ax[1].set_title(f"Confusion matrix (threshold {thr[best_c]:.2f})")
    fig.tight_layout(); fig.savefig(FIG / "04_classification.png", dpi=140); plt.close(fig)

    imp = permutation_importance(clf, test[FEATURES], test.will_buy, scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    fig, a = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=imp.head(10).values, y=imp.head(10).index, ax=a, color="#2a78d6")
    a.set_title("What drives the purchase prediction"); a.set_xlabel("Drop in ROC AUC when shuffled"); a.set_ylabel("")
    fig.tight_layout(); fig.savefig(FIG / "05_importance.png", dpi=140); plt.close(fig)

    dec = pd.DataFrame({"p": p, "y": test.will_buy.values, "spend": test.future_spend.values})
    dec["decile"] = pd.qcut(dec.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    lift = dec.groupby("decile", observed=True).agg(buy_rate=("y", "mean"), predicted=("p", "mean"), spend=("spend", "sum"))
    lift["lift"] = lift.buy_rate / dec.y.mean()
    fig, a = plt.subplots(figsize=(8, 4))
    a.bar(lift.index.astype(int), lift.buy_rate, color="#2a78d6", label="Actual buy rate")
    a.plot(lift.index.astype(int), lift.predicted, "o-", c="#104281", label="Predicted")
    a.set_xlabel("Decile (1 = most likely)"); a.set_ylabel("Share who bought"); a.legend(); a.set_title("Decile performance on test quarter")
    fig.tight_layout(); fig.savefig(FIG / "06_deciles.png", dpi=140); plt.close(fig)

    for df, n in [(val_c, "validation_classification"), (val_r, "validation_regression"),
                  (test_c, "test_classification"), (test_r, "test_regression"), (lift.reset_index(), "test_deciles")]:
        df.round(3).to_csv(OUT / f"{n}.csv", index=False)
    return dict(best_c=best_c, best_r=best_r, threshold=thr[best_c], val_c=val_c, val_r=val_r, test_c=test_c,
                test_r=test_r, ablation=ablation, importance=imp, lift=lift, clf=clf, reg=reg,
                base_rates=dict(train=train.will_buy.mean(), valid=valid.will_buy.mean(), test=test.will_buy.mean()))
