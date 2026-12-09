# 🧠 NeuroGuard – Brain Stroke Prediction

A Streamlit app that trains, compares and serves machine-learning models
for stroke risk prediction. Converted from a Flask app, and extended with
in-app training and an honest evaluation pipeline.

## Features
- **Train Model** – choose Random Forest, Bagging, Gradient Boosting or
  Logistic Regression; tune trees, depth, test size and seed
- **Imbalance handling** – up-sampling (training set only) or class weights;
  options are filtered to what each algorithm supports
- **Unique model IDs** – name every training run; duplicates are rejected
- **Predict** – pick any trained model (shown as `algorithm · ID`) and score a patient
- **Performance** – side-by-side accuracy, precision, recall, F1, ROC-AUC
  and confusion matrices
- **Explore** – class balance, distributions and correlation heatmap
- **Dataset** – upload your own CSV; export trained models as `.pkl`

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