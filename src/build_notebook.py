"""Create and execute notebooks/customer_analysis.ipynb."""
import nbformat as nbf
from nbclient import NotebookClient
from config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
 md("# Customer segmentation and purchase prediction\n\n**All data is synthetic.** Results show the method, not a real business.\n\nQuestions: who are our customers, who will buy in the next 90 days, and what should marketing do?"),
 code("import sys; sys.path.insert(0, '../src')\nimport pandas as pd, matplotlib.pyplot as plt, seaborn as sns\nfrom IPython.display import Image, display\nimport pipeline, clean_data\nfrom config import FIG, CLEAN, OUT\nr = pipeline.main(); m = r['m']"),
 md("## 1. Data cleaning\nMissing demographics are imputed later, inside the model pipeline, so test data never influences training."),
 code("pd.read_csv(OUT / 'data_quality_log.csv')"),
 md("## 2. Exploration"),
 code("c = pd.read_csv(CLEAN/'customers.csv'); p = pd.read_csv(CLEAN/'purchases.csv', parse_dates=['order_date'])\nfig, ax = plt.subplots(1, 3, figsize=(14, 3.5))\nsns.histplot(c.age.dropna(), bins=25, ax=ax[0]).set_title('Age')\np.groupby(p.order_date.dt.to_period('M')).order_id.nunique().plot(ax=ax[1], title='Orders per month')\np.groupby('category').net_amount.sum().sort_values().plot.barh(ax=ax[2], title='Sales by category')\nplt.tight_layout()"),
 md("## 3. Feature engineering\nFeatures come from `sql/features.sql`, computed as of a cutoff date. `monetary` is historical customer lifetime value."),
 code("print(open('../sql/features.sql').read())"),
 code("r['scores'].head()"),
 md("## 4. Segmentation (K-Means)\nk is picked from 3 to 6 (what marketing can run), needing stability above 0.9, then best silhouette. k=2 scores higher on silhouette but only separates active from inactive. Separation is modest, so treat segments as a working grouping."),
 code("display(r['diag'].round(3)); print('chosen k =', r['k'])\nfor f in ['01_choosing_k', '02_segment_profiles', '03_segment_map']: display(Image(FIG/f'{f}.png'))"),
 code("r['summary'].T"),
 md("## 5. Modelling\nTarget A: buys in the next 90 days. Target B: spend in the next 90 days.\n\nTraining snapshots run from March 2024 to March 2025, validation is June 2025, and the test is September 2025 (predicting Q4). Models and threshold are chosen on validation only."),
 code("display(m['val_c'].round(3), m['val_r'].round(3)); print('chosen:', m['best_c'], '|', m['best_r']); print('Demographics ablation (validation ROC AUC):', {k: round(float(v), 4) for k, v in m['ablation'].items()})"),
 md("## 6. Evaluation on the untouched test quarter"),
 code("display(m['test_c'].round(3), m['test_r'].round(3))\nfor f in ['04_classification', '05_importance', '06_deciles']: display(Image(FIG/f'{f}.png'))"),
 md("## 7. Reading the results\n- Compare against the simple rule *bought in last 90 days*: the model ranks customers much better (ROC AUC), while accuracy improves only slightly.\n- Recency carries most of the signal. Demographics add nothing measurable here.\n- Individual spend is noisy (R² about 0.4). Use it to rank and to total, not to promise a figure per person.\n- Test campaigns against a random holdout group: the model predicts who will buy, not who will buy *because of* an offer."),
]
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks/customer_analysis.ipynb")
print("notebook executed")
