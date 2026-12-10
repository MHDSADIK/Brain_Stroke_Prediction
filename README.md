# 🧠 NeuroGuard – Brain Stroke Prediction

A Streamlit app that trains, compares and serves machine-learning models
for stroke risk prediction. Converted from a Flask app, and extended with
in-app training and an honest evaluation pipeline.

## Features
- **Upload & Train (one page)** – upload a CSV, click **Train Models**, and all seven
  algorithms (see below) are trained with curated settings and compared. The best model for the chosen metric (ROC-AUC by
  default) is recommended, but any model can be picked and is then pre-selected on Predict
- **Imbalance handling** – up-sampling (training set only) or class weights, chosen per algorithm
- **Predict** – pick any trained model (shown as `algorithm · ID`) and score a patient
- **Performance** – side-by-side accuracy, precision, recall, F1, ROC-AUC
  and confusion matrices
- **Explore** – class balance, distributions and correlation heatmap
- Export any trained model as `.pkl`

## Upload & Train page
1. **Upload** a CSV (or keep the bundled one). The data is validated first: required columns,
   numeric 0/1 `stroke`, at least 100 rows and 10 patients per class. Incomplete rows or
   unrecognised categories are excluded with a warning, and `Id` is ignored.
2. **Train Models** trains all seven algorithms with live progress. If one algorithm fails, the others still finish.
3. **Compare** – ranked table, metric chart and a 🏆 recommendation. Choose **Overall
   Performance** (default) or any single metric under "Recommend by"; the ranking updates
   instantly without retraining.
4. **Choose** any trained model to inspect (confusion matrix, feature importance, `.pkl`
   download). Trained models also appear on the Performance and Predict pages.

Settings are fixed, curated defaults, not a per-dataset hyperparameter search:

| Algorithm | Family | Defaults | Imbalance | Preprocessing |
|---|---|---|---|---|
| Random Forest | bagged trees | 200 trees, depth 3 | class weights | label encoding |
| Bagging | bagged trees | 100 estimators | up-sampling | label encoding |
| Gradient Boosting | boosted trees | 50 trees, depth 2 | up-sampling | label encoding |
| Logistic Regression | linear | max_iter 2000 | class weights | label enc. + scaling |
| Support Vector Machine | margin-based | RBF, C=1.0 | class weights | one-hot + scaling |
| K-Nearest Neighbors | instance-based | k=15 | up-sampling | one-hot + scaling |
| Naive Bayes | probabilistic | Gaussian | up-sampling | one-hot + scaling |

### Parameter customization
Under **2 · Train**, choose **Recommended defaults** (the table above) or **Custom parameters**.
Custom mode shows one tab per algorithm with its hyperparameters (e.g. trees, depth, learning rate,
C, kernel, k, imbalance handling), validates every value, and previews the final settings, with
changes from the defaults flagged, before training. Custom values apply only to the session they
are trained in; the defaults are never modified. The exact hyperparameters used are stored with
each model and its Training ID, and are shown under "Hyperparameters used" in the results.

The last three complement the tree and linear models. Their categorical columns are one-hot
encoded inside the model, so Predict feeds them the same inputs as every other model. The SVM
has no probability output, so its stroke score is a sigmoid of its decision margin.
Like all scores here, it ranks risk; it is not a calibrated probability.

### Overall Performance score
Each metric is scaled to 0–1 (1 = best), multiplied by its weight and summed:
ROC-AUC 30%, F1 25%, Recall 20%, Precision 15%, Accuracy 10%. Accuracy is weighted lowest
because it is inflated by the ~95% no-stroke majority. Metrics already on a 0–1 scale are
used as-is; unbounded ones are min–max scaled across the models. The scorer is task-aware:
for regression metrics (R², RMSE, MAE) lower-is-better errors are inverted before weighting.
The app currently trains classifiers only, so the regression branch is covered by unit-style
checks, not by a UI flow. Scores compare the models within one run; they are not absolute quality.

## What I fixed from the original project
1. **Encoding mismatch** – the Flask app encoded inputs differently from
   the notebook, so predictions were made on mislabelled values.
2. **Data leakage** – up-sampling before the train/test split put duplicate
   patients in both sets and inflated accuracy to ~99%. The split now
   happens first.
3. **`Id` column** – detected and excluded because it leaks the target.

## Results (held-out test set, no leakage)
| Setting | Recall | F1 | ROC-AUC |
|---|---|---|---|
| Random Forest, shallow (depth 3, class weights) | 0.89 | 0.22 | 0.83 |
| Gradient Boosting (50 trees, depth 2) | 0.81 | 0.23 | 0.84 |
| Logistic Regression (class weights) | 0.79 | 0.23 | 0.83 |

Default Random Forest reaches ~94% accuracy but catches only ~4% of strokes,
so accuracy alone is misleading on this 5%-positive dataset.

## Run locally
pip install -r requirements.txt
streamlit run streamlit_app.py

## Tests
pip install pytest && pytest tests -v   # 49 tests

## Tech stack
Python · Streamlit · scikit-learn · pandas · NumPy · matplotlib · seaborn

> Educational project, not a medical diagnosis tool.