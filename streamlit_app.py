"""
Brain Stroke Prediction (Streamlit)
Run:  streamlit run streamlit_app.py
"""
from pathlib import Path
import pickle
import re
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils import resample

st.set_page_config(page_title="Brain Stroke Prediction", page_icon="🧠", layout="wide")
BASE_DIR = Path(__file__).resolve().parent

# ───────────────────────── Config ─────────────────────────
PICKLES = {"Random Forest": "brain_random.pkl", "Bagging": "brain_bagging.pkl"}
DATASETS = ["brain_stroke.csv", "upload.csv", "DATASET/brain_stroke.csv"]

# Encodings identical to model.ipynb (the old Flask app used different ones)
GENDER = {"Male": 0, "Female": 1}
MARRIED = {"Yes": 0, "No": 1}
WORK = {"Private": 0, "Self-employed": 1, "Govt_job": 2, "children": 3}
RESIDENCE = {"Urban": 0, "Rural": 1}
SMOKING = {"formerly smoked": 0, "never smoked": 1, "smokes": 2, "Unknown": 3}
FEATURES = ["gender", "age", "hypertension", "heart_disease", "ever_married",
            "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]
NEUTRAL_ID = 2491  # only for legacy pickles that were trained with an Id column

# ───────────────────────── Helpers ─────────────────────────
def hero(title, sub):
    st.title(title)
    st.caption(sub)


def stats(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def card(title, text):
    return f"**{title}**\n\n{text}"


def section(text):
    st.subheader(text)


# ───────────────────────── Data ─────────────────────────
@st.cache_data(show_spinner=False)
def load_default_dataset():
    for name in DATASETS:
        if (BASE_DIR / name).exists():
            return pd.read_csv(BASE_DIR / name, encoding="unicode_escape")
    return None


def active_dataset():
    return st.session_state.get("uploaded_df", load_default_dataset())


def encode(df):
    out = df.drop(columns=["Id"], errors="ignore").copy()
    for col, mp in [("gender", GENDER), ("ever_married", MARRIED), ("work_type", WORK),
                    ("Residence_type", RESIDENCE), ("smoking_status", SMOKING)]:
        out[col] = out[col].map(mp)
    return out.dropna()


# ───────────────────────── Training ─────────────────────────
ALGOS = ["Random Forest", "Bagging", "Gradient Boosting", "Logistic Regression",
         "Support Vector Machine", "K-Nearest Neighbors", "Naive Bayes"]
IMBALANCE = ["Up-sample stroke cases (training set only)", "Class weights", "None"]
_IMB_UP = [IMBALANCE[0], IMBALANCE[2]]  # algorithms without a class_weight option


def _p(key, label, kind, default, **kw):
    return dict(key=key, label=label, kind=kind, default=default, **kw)


# Hyperparameters each algorithm exposes. `default` is the recommended value. The defaults are
# the single source of truth for "Recommended defaults" mode; custom mode only ever builds NEW dicts,
# so editing parameters can never change them.
PARAM_SPECS = {
    "Random Forest": [
        _p("n_estimators", "Number of trees", "int", 200, lo=10, hi=2000, step=10,
           help="More trees are more stable but slower."),
        _p("max_depth", "Max depth (0 = unlimited)", "int", 3, lo=0, hi=50, step=1,
           help="Shallow trees generalise better on this imbalanced data."),
        _p("min_samples_leaf", "Min samples per leaf", "int", 1, lo=1, hi=200, step=1,
           help="Larger values smooth the model and reduce overfitting."),
        _p("max_features", "Features per split", "choice", "sqrt", options=["sqrt", "log2", "all"]),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[1], options=IMBALANCE),
    ],
    "Bagging": [
        _p("n_estimators", "Number of estimators", "int", 100, lo=10, hi=1000, step=10),
        _p("max_samples", "Sample fraction per estimator", "float", 1.0, lo=0.1, hi=1.0, step=0.05),
        _p("max_features", "Feature fraction per estimator", "float", 1.0, lo=0.1, hi=1.0, step=0.05),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[0], options=_IMB_UP),
    ],
    "Gradient Boosting": [
        _p("n_estimators", "Number of trees", "int", 50, lo=10, hi=1000, step=10),
        _p("max_depth", "Max depth", "int", 2, lo=1, hi=10, step=1),
        _p("learning_rate", "Learning rate", "float", 0.1, lo=0.001, hi=1.0, step=0.01, fmt="%.3f",
           help="Lower rates need more trees."),
        _p("subsample", "Subsample fraction", "float", 1.0, lo=0.1, hi=1.0, step=0.05),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[0], options=_IMB_UP),
    ],
    "Logistic Regression": [
        _p("C", "Inverse regularisation (C)", "float", 1.0, lo=0.001, hi=1000.0, step=0.1, fmt="%.3f",
           help="Smaller C = stronger regularisation."),
        _p("max_iter", "Max iterations", "int", 2000, lo=100, hi=20000, step=100),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[1], options=IMBALANCE),
    ],
    "Support Vector Machine": [
        _p("C", "Regularisation (C)", "float", 1.0, lo=0.01, hi=1000.0, step=0.1, fmt="%.2f"),
        _p("kernel", "Kernel", "choice", "rbf", options=["rbf", "linear", "poly", "sigmoid"]),
        _p("gamma", "Gamma", "choice", "scale", options=["scale", "auto"],
           help="Ignored by the linear kernel."),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[1], options=IMBALANCE),
    ],
    "K-Nearest Neighbors": [
        _p("n_neighbors", "Neighbors (k)", "int", 15, lo=1, hi=200, step=1),
        _p("weights", "Neighbor weighting", "choice", "uniform", options=["uniform", "distance"]),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[0], options=_IMB_UP),
    ],
    "Naive Bayes": [
        _p("var_smoothing", "Variance smoothing", "choice", 1e-9,
           options=[1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]),
        _p("imbalance", "Class imbalance", "choice", IMBALANCE[0], options=_IMB_UP),
    ],
}
DEFAULT_PARAMS = {a: {s["key"]: s["default"] for s in specs} for a, specs in PARAM_SPECS.items()}


def hp(algo, p, key):
    """Hyperparameter `key` from p, falling back to the recommended default."""
    v = p.get(key)
    return DEFAULT_PARAMS[algo][key] if v is None else v


def validate_params(algo, p, n_train=None):
    """Return a list of human-readable problems with the parameters of one algorithm (empty = valid)."""
    errors = []
    for s in PARAM_SPECS[algo]:
        v, name = p.get(s["key"]), f"{algo} – {s['label']}"
        if v is None or isinstance(v, bool) or (isinstance(v, float) and not np.isfinite(v)):
            errors.append(f"{name}: a valid value is required.")
        elif s["kind"] == "choice":
            if v not in s["options"]:
                errors.append(f"{name}: '{v}' is not one of {s['options']}.")
        elif not isinstance(v, (int, float, np.integer, np.floating)):
            errors.append(f"{name}: must be a number.")
        elif s["kind"] == "int" and float(v) != int(v):
            errors.append(f"{name}: must be a whole number.")
        elif not s["lo"] <= v <= s["hi"]:
            errors.append(f"{name}: {v} is outside the allowed range {s['lo']} – {s['hi']}.")
    if not errors and algo == "K-Nearest Neighbors" and n_train and p["n_neighbors"] > n_train:
        errors.append(f"{algo} – Neighbors (k): {p['n_neighbors']} exceeds the ~{n_train:,} training rows.")
    return errors


def coerce_params(algo, p):
    """Cast validated values to their native types (int / float) and fill anything missing with defaults."""
    out = {}
    for s in PARAM_SPECS[algo]:
        v = hp(algo, p, s["key"])
        out[s["key"]] = int(round(v)) if s["kind"] == "int" else float(v) if s["kind"] == "float" else v
    return out


def _fmt_val(v):
    if isinstance(v, str):
        return v.replace(" (training set only)", "")
    return f"{v:g}" if isinstance(v, float) else str(v)


def describe_params(algo, p, skip=("imbalance",)):
    return ", ".join(f"{s['key']}={_fmt_val(hp(algo, p, s['key']))}"
                     for s in PARAM_SPECS[algo] if s["key"] not in skip)


def changed_params(algo, p):
    """Names of the parameters that differ from the recommended defaults."""
    return [s["key"] for s in PARAM_SPECS[algo] if hp(algo, p, s["key"]) != s["default"]]


def model_label(key, entry):
    """Dropdown label = algorithm name + unique ID (no repeat if the ID already starts with it)."""
    algo = entry.get("algo", "")
    return key if not algo or key.lower().startswith(algo.lower()) else f"{algo} · {key}"

def build_model(algo, p):
    cw = "balanced" if p["imbalance"] == "Class weights" else None
    g = lambda key: hp(algo, p, key)
    if algo == "Random Forest":
        mf = g("max_features")
        return RandomForestClassifier(n_estimators=g("n_estimators"), max_depth=g("max_depth") or None,
                                      min_samples_leaf=g("min_samples_leaf"),
                                      max_features=None if mf == "all" else mf,
                                      class_weight=cw, random_state=p["seed"], n_jobs=-1)
    if algo == "Bagging":
        return BaggingClassifier(n_estimators=g("n_estimators"), max_samples=g("max_samples"),
                                 max_features=g("max_features"), random_state=p["seed"])
    if algo == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=g("n_estimators"), max_depth=g("max_depth") or 3,
                                          learning_rate=g("learning_rate"), subsample=g("subsample"),
                                          random_state=p["seed"])
    if algo == "Logistic Regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=g("C"), max_iter=g("max_iter"), class_weight=cw))
    # Distance / margin / probabilistic models: one-hot the categorical codes (they are arbitrary
    # labels, not magnitudes) and scale the numeric columns.
    if algo == "Support Vector Machine":
        return make_pipeline(onehot_scaler(), SVC(C=g("C"), kernel=g("kernel"), gamma=g("gamma"), class_weight=cw))
    if algo == "K-Nearest Neighbors":
        return make_pipeline(onehot_scaler(), KNeighborsClassifier(n_neighbors=g("n_neighbors"),
                                                                   weights=g("weights"), n_jobs=-1))
    if algo == "Naive Bayes":
        return make_pipeline(onehot_scaler(), GaussianNB(var_smoothing=g("var_smoothing")))
    raise ValueError(f"Unsupported algorithm: {algo}")


def positive_score(model, X):
    """Stroke score in 0-1. Uses predict_proba when the model has it; the SVM exposes only a margin
    (decision_function), which is squashed with a sigmoid. Either way it is a ranking score, not a
    calibrated probability."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-np.clip(model.decision_function(X), -30, 30)))


def onehot_scaler():
    """Preprocessing for models fed plain NumPy arrays in FEATURES order (so Predict works unchanged)."""
    cat = [FEATURES.index(c) for c in CATEGORICAL_MAPS]
    num = [i for i in range(len(FEATURES)) if i not in cat]
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                              ("num", StandardScaler(), num)], sparse_threshold=0)  # dense: GaussianNB needs it


def train_and_evaluate(raw, algo, p):
    """Split FIRST, then balance the training set only, so metrics are honest."""
    df = encode(raw)
    X, y = df[FEATURES], df["stroke"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=p["test_size"],
                                              random_state=p["seed"], stratify=y)
    if p["imbalance"].startswith("Up-sample"):
        tr = pd.concat([X_tr, y_tr], axis=1)
        maj, mino = tr[tr.stroke == 0], tr[tr.stroke == 1]
        up = resample(mino, replace=True, n_samples=len(maj), random_state=p["seed"])
        tr = pd.concat([maj, up]).sample(frac=1, random_state=p["seed"])
        X_tr, y_tr = tr[FEATURES], tr["stroke"]
    model = build_model(algo, p).fit(X_tr.values, y_tr.values)
    pred = model.predict(X_te.values)
    proba = positive_score(model, X_te.values)
    est = model[-1] if hasattr(model, "steps") else model
    imp = getattr(est, "feature_importances_", None)
    if imp is None and hasattr(est, "coef_"):
        imp = np.abs(est.coef_[0])
    if imp is not None and len(imp) != len(FEATURES):
        imp = None  # e.g. linear SVM on one-hot columns: coefficients no longer map 1:1 to the input features
    return {
        "model": model, "algo": algo, "params": p, "n_test": len(y_te),
        "metrics": {"Accuracy": accuracy_score(y_te, pred),
                    "Precision": precision_score(y_te, pred, zero_division=0),
                    "Recall": recall_score(y_te, pred, zero_division=0),
                    "F1": f1_score(y_te, pred, zero_division=0),
                    "ROC-AUC": roc_auc_score(y_te, proba)},
        "cm": confusion_matrix(y_te, pred),
        "importance": None if imp is None else pd.Series(imp, index=FEATURES).sort_values(),
    }


@st.cache_resource(show_spinner="Preparing baseline models…")
def baseline_models():
    raw = load_default_dataset()
    if raw is None:
        return {}
    p = dict(n_estimators=60, max_depth=0, test_size=0.2, seed=23, imbalance=IMBALANCE[0])
    return {f"{a} (baseline)": train_and_evaluate(raw, a, p) for a in ["Random Forest", "Bagging"]}


def init_registry():
    if "registry" in st.session_state:
        return
    reg = {}
    for label, fname in PICKLES.items():
        path = BASE_DIR / fname
        if path.exists():
            try:
                with open(path, "rb") as f:
                    reg[f"{label} (pickle)"] = {"model": pickle.load(f), "algo": label, "metrics": None,
                                                "cm": None, "importance": None, "params": {}}
            except Exception:
                pass
    reg.update(baseline_models())
    st.session_state["registry"] = reg


# ───────────────────────── Pages ─────────────────────────
def page_home():
    hero("🧠 Brain Stroke Prediction", "Train, compare and use machine-learning models that estimate stroke risk from health data.")
    df = active_dataset()
    reg = st.session_state["registry"]
    stats([("Patients in dataset", f"{len(df):,}" if df is not None else "—"),
           ("Input features", len(FEATURES)),
           ("Models available", len(reg)),
           ("Algorithms", len(ALGOS))])
    st.write("")
    c = st.columns(3)
    c[0].markdown(card("🚀 Upload & Train", "Upload a dataset and train every algorithm in one click, with the best model recommended."), unsafe_allow_html=True)
    c[1].markdown(card("🔮 Predict", "Enter a patient's details and get an instant result from any trained model."), unsafe_allow_html=True)
    c[2].markdown(card("📊 Compare", "See accuracy, recall, F1, ROC-AUC and confusion matrices side by side."), unsafe_allow_html=True)
    st.info("Educational project only – not a medical diagnosis tool.")


def page_predict():
    hero("🔮 Predict", "Enter patient details and choose which model to use.")
    reg = st.session_state["registry"]
    if not reg:
        st.error("No models yet – train some on the Upload & Train page.")
        return
    names = list(reg)
    default = names.index(st.session_state["last_trained"]) if st.session_state.get("last_trained") in reg else 0
    yn = lambda v: "Yes" if v else "No"

    with st.form("predict"):
        c = st.columns(3)
        gender = c[0].selectbox("Gender", list(GENDER))
        age = c[1].number_input("Age", 0.0, 120.0, 45.0, 1.0)
        married = c[2].selectbox("Ever married", list(MARRIED))
        c = st.columns(3)
        hyp = c[0].selectbox("Hypertension", [0, 1], format_func=yn)
        heart = c[1].selectbox("Heart disease", [0, 1], format_func=yn)
        work = c[2].selectbox("Work type", list(WORK))
        c = st.columns(3)
        res_t = c[0].selectbox("Residence", list(RESIDENCE))
        glucose = c[1].number_input("Avg glucose (mg/dL)", 40.0, 400.0, 100.0, 0.5)
        bmi = c[2].number_input("BMI", 10.0, 70.0, 25.0, 0.1)
        c = st.columns(2)
        smoke = c[0].selectbox("Smoking status", list(SMOKING))
        choice = c[1].selectbox("Model", names, index=default)
        go = st.form_submit_button("Predict", width="stretch")
    if not go:
        return

    x = np.array([[GENDER[gender], age, hyp, heart, MARRIED[married], WORK[work],
                   RESIDENCE[res_t], glucose, bmi, SMOKING[smoke]]], dtype=float)
    model = reg[choice]["model"]
    n = getattr(model, "n_features_in_", x.shape[1])
    legacy_id = n == x.shape[1] + 1
    if legacy_id:
        x = np.hstack([[[NEUTRAL_ID]], x])
    try:
        pred = int(model.predict(x)[0])
        score = float(positive_score(model, x)[0])
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return
    msg = ("⚠️ Stroke risk detected" if pred else "✅ No stroke predicted") + f" — model: {choice}"
    (st.error if pred else st.success)(msg)
    st.progress(min(max(score, 0.0), 1.0), text=f"Model stroke score: {score:.0%}")
    st.caption("Scores are not calibrated real-world probabilities because training data is class-balanced.")
    if legacy_id:
        st.warning("This pickle was trained with the `Id` column (data leakage). Retrain on the Upload & Train page.")


def page_performance():
    hero("📊 Performance", "Compare the models of one training session.")
    sid = session_filter("perf_session_filter", include_baseline=True)
    scored = {} if sid is None else {k: v for k, v in registry_for(sid).items() if v["metrics"]}
    if not scored:
        st.info("Train a model to see metrics here.")
        return
    table = pd.DataFrame({model_label(k, v): v["metrics"] for k, v in scored.items()}).T
    table.index.name = "Model (algorithm · ID)"
    st.dataframe(table.style.format("{:.3f}").background_gradient(cmap="Purples", axis=0),
                 width="stretch")
    st.caption("All metrics use a held-out split with balancing applied to training data only. "
               "Pickled models are excluded because their original test split isn't known.")
    section("Metric comparison")
    st.bar_chart(table[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]],
                 color=["#6366f1", "#f97316", "#06b6d4", "#10b981", "#ec4899"])
    section("Confusion matrices")
    cols = st.columns(min(3, len(scored)))
    for i, (k, v) in enumerate(scored.items()):
        with cols[i % len(cols)]:
            fig, ax = plt.subplots(figsize=(3.6, 3))
            sns.heatmap(v["cm"], annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax,
                        xticklabels=["No", "Stroke"], yticklabels=["No", "Stroke"])
            ax.set_title(k, fontsize=9)
            st.pyplot(fig); plt.close(fig)


def page_charts():
    hero("📈 Explore", "Understand the data behind the models.")
    df = active_dataset()
    if df is None:
        st.error("No dataset available.")
        return
    t1, t2, t3, t4 = st.tabs(["Target balance", "Categories", "Distributions", "Correlation"])
    hue = "stroke" if "stroke" in df else None
    with t1:
        if hue:
            st.bar_chart(df["stroke"].map({0: "No Stroke", 1: "Stroke"}).value_counts(), color="#6366f1")
    with t2:
        cats = [c for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"] if c in df]
        if cats:
            col = st.selectbox("Feature", cats)
            fig, ax = plt.subplots(figsize=(7, 3.4))
            sns.countplot(data=df, x=col, hue=hue, ax=ax)
            st.pyplot(fig); plt.close(fig)
    with t3:
        nums = [c for c in ["age", "avg_glucose_level", "bmi"] if c in df]
        if nums:
            col = st.selectbox("Feature ", nums)
            fig, ax = plt.subplots(figsize=(7, 3.4))
            sns.histplot(data=df, x=col, hue=hue, kde=True, element="step", ax=ax)
            st.pyplot(fig); plt.close(fig)
    with t4:
        if set(FEATURES) <= set(df.columns):
            fig, ax = plt.subplots(figsize=(8, 5.5))
            sns.heatmap(encode(df).corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            st.pyplot(fig); plt.close(fig)


# ───────────────────────── Unified upload & train ─────────────────────────
# Recommended per-algorithm settings (DEFAULT_PARAMS, defined with PARAM_SPECS above) need no manual
# configuration. They follow the held-out results in the README (shallow trees / class weighting
# favour recall on this ~5%-positive dataset). They are sensible defaults, not a per-dataset search.
# Users may switch to custom parameters per training session; the defaults are never modified.
AUTO_SEED, AUTO_TEST_SIZE = 42, 0.20
MODE_DEFAULT, MODE_CUSTOM = "Recommended defaults", "Custom parameters"
AUTO_PREPROCESSING = {"Logistic Regression": "Label encoding + standard scaling",
                      **{a: "One-hot encoding + standard scaling"
                         for a in ("Support Vector Machine", "K-Nearest Neighbors", "Naive Bayes")}}
OVERALL = "Overall Performance"
# metric -> (weight, higher_is_better, bounded_0_1). Weights per task sum to 1.
# Classification weights favour ranking quality and minority-class metrics; Accuracy is
# down-weighted because it is inflated by the ~95% majority class.
METRIC_SPECS = {
    "classification": {"ROC-AUC": (0.30, True, True), "F1": (0.25, True, True), "Recall": (0.20, True, True),
                       "Precision": (0.15, True, True), "Accuracy": (0.10, True, True)},
    "regression": {"R2": (0.50, True, True), "RMSE": (0.30, False, False), "MAE": (0.20, False, False)},
}
TIEBREAK = ("ROC-AUC", "F1", "Recall", "R2")
CHART_COLORS = ["#6366f1", "#f97316", "#06b6d4", "#10b981", "#ec4899"]
METRIC_HELP = {
    OVERALL: "Weighted blend of all metrics (see the table below), so no single metric decides the winner.",
    "ROC-AUC": "Threshold-independent ranking quality – a robust default on imbalanced data.",
    "F1": "Balances precision and recall on the stroke class.",
    "Recall": "Share of real strokes caught – favours screening, at the cost of false alarms.",
    "Precision": "Share of predicted strokes that are real – favours fewer false alarms.",
    "Accuracy": "Overall hit rate. Misleading here: predicting 'no stroke' for everyone scores ~95%.",
}
NUMERIC_COLS = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "stroke"]
CATEGORICAL_MAPS = {"gender": GENDER, "ever_married": MARRIED, "work_type": WORK,
                    "Residence_type": RESIDENCE, "smoking_status": SMOKING}
MIN_ROWS, MIN_PER_CLASS = 100, 10


def read_uploaded_csv(file):
    """Read an uploaded CSV (UTF-8 first, then the legacy encoding used elsewhere in the app)."""
    last_err = None
    for enc in ("utf-8-sig", "unicode_escape"):
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_err = e
    else:
        raise last_err
    df.columns = df.columns.astype(str).str.strip()
    if df.empty or df.shape[1] == 0:
        raise ValueError("the file contains no data rows.")
    return df


def prepare_training_data(raw):
    """Validate and clean a dataset for training. Returns (clean_df or None, errors, warnings)."""
    errors, warnings = [], []
    missing = [c for c in FEATURES + ["stroke"] if c not in raw.columns]
    if missing:
        return None, [f"Dataset is missing required columns: {missing}"], warnings
    if "Id" in raw.columns:
        warnings.append("`Id` column ignored – it leaks the target.")
    df = raw[FEATURES + ["stroke"]].copy()
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for col, mp in CATEGORICAL_MAPS.items():
        df[col] = df[col].astype("string").str.strip()
        unknown = sorted(set(df[col].dropna()) - set(mp))
        if unknown:
            warnings.append(f"`{col}` has unrecognised values {unknown[:5]} – those rows are excluded.")
    if df["stroke"].isna().all():
        return None, ["The `stroke` column must contain numeric 0/1 values (1 = stroke)."], warnings
    usable = encode(df)
    dropped = len(df) - len(usable)
    if dropped:
        warnings.append(f"{dropped:,} of {len(df):,} rows have missing or unrecognised values and are excluded.")
    if usable.empty:
        return None, ["No usable rows remain after cleaning."], warnings
    if not set(usable["stroke"].unique()) <= {0, 1}:
        return None, ["The `stroke` column must contain only 0 and 1."], warnings
    clean = df.loc[usable.index].copy()
    clean["stroke"] = clean["stroke"].astype(int)
    n_pos = int(clean["stroke"].sum())
    n_neg = len(clean) - n_pos
    if len(clean) < MIN_ROWS:
        errors.append(f"Only {len(clean):,} usable rows – at least {MIN_ROWS} are needed to train and evaluate.")
    if min(n_pos, n_neg) < MIN_PER_CLASS:
        errors.append(f"Need at least {MIN_PER_CLASS} patients in each class "
                      f"(found {n_pos} stroke / {n_neg} no-stroke).")
    return (None if errors else clean), errors, warnings


def data_signature(df):
    return int(pd.util.hash_pandas_object(df, index=False).sum())


BASELINE = "__baseline__"  # filter value for the pre-loaded baseline models (they belong to no training session)


def new_training_id(registry):
    """Next unused Training ID (T001, T002, …). IDs are never reused, so no session can overwrite another."""
    taken = {k.lower() for k in registry}
    sessions = st.session_state.get("train_sessions", {})
    n = st.session_state.get("auto_run", 0) + 1
    while f"T{n:03d}" in sessions or any(f"{a} (T{n:03d})".lower() in taken for a in ALGOS):
        n += 1
    return n, f"T{n:03d}"


def session_label(sid):
    if sid == BASELINE:
        return "Baseline models (pre-loaded, not from a training run)"
    s = st.session_state["train_sessions"][sid]
    return f"{sid} · {s['created']} · {s['source']} · {len(s['keys'])} models"


def session_filter(key, include_baseline=False):
    """Dropdown of training sessions (newest first). Returns the chosen Training ID, BASELINE, or None.
    The choice is remembered across pages in session state; `key` is the widget key."""
    reg = st.session_state["registry"]
    opts = list(st.session_state.get("train_sessions", {}))[::-1]
    if include_baseline and any(v.get("metrics") and "session" not in v for v in reg.values()):
        opts.append(BASELINE)
    if not opts:
        return None
    current = st.session_state.get("active_session")

    def remember():
        st.session_state["active_session"] = st.session_state[key]
        st.session_state.pop("auto_selected_model", None)  # model picker snaps back to the recommendation

    return st.selectbox("Training session", opts, index=opts.index(current) if current in opts else 0,
                        key=key, format_func=session_label, on_change=remember,
                        help="Each training run has its own Training ID. Pick one to see only its models and results.")


def session_models(sid):
    """The stored models of one training session as {algorithm: entry}."""
    reg = st.session_state["registry"]
    keys = st.session_state["train_sessions"][sid]["keys"]
    return {a: reg[k] for a, k in keys.items() if k in reg}


def registry_for(sid):
    """{registry key: entry} for one session, or for the baseline models when sid is BASELINE."""
    reg = st.session_state["registry"]
    if sid == BASELINE:
        return {k: v for k, v in reg.items() if "session" not in v}
    return {k: v for k, v in reg.items() if v.get("session") == sid}


def run_auto_training(clean, source="dataset", params=None, mode=MODE_DEFAULT):
    """Train every supported algorithm (recommended defaults unless `params` is given), showing live progress.
    The exact hyperparameters are stored on each model and on the training session."""
    params = {a: dict((params or {}).get(a) or DEFAULT_PARAMS[a]) for a in ALGOS}  # private copy for this session
    reg = st.session_state["registry"]
    run, sid = new_training_id(reg)
    keys, times, failed = {}, {}, {}
    started = time.perf_counter()
    bar = st.progress(0.0, text="Preparing…")
    with st.status("Training all models…", expanded=True) as status:
        for i, algo in enumerate(ALGOS):
            bar.progress(i / len(ALGOS), text=f"Training {algo} ({i + 1}/{len(ALGOS)})…")
            p = dict(params[algo], test_size=AUTO_TEST_SIZE, seed=AUTO_SEED)
            t0 = time.perf_counter()
            try:
                res = train_and_evaluate(clean, algo, p)
            except Exception as e:  # one failing algorithm must not stop the others
                failed[algo] = str(e)
                st.write(f"❌ **{algo}** failed: {e}")
                continue
            times[algo] = time.perf_counter() - t0
            key = f"{algo} ({sid})"
            if key in reg:  # cannot happen (IDs are unique) – but never overwrite a stored model
                raise RuntimeError(f"Model ID {key} already exists")
            res["id"], res["session"], res["param_mode"] = key, sid, mode
            reg[key] = res
            keys[algo] = key
            st.write(f"✅ **{algo}** trained in {times[algo]:.1f}s")
        total = time.perf_counter() - started
        bar.progress(1.0, text="Training complete" if keys else "Training failed")
        status.update(label=f"Trained {len(keys)} of {len(ALGOS)} models in {total:.1f}s"
                      if keys else "Training failed",
                      state="complete" if keys else "error", expanded=bool(failed))
    if not keys:
        st.error("None of the models could be trained on this dataset. See the messages above.")
        return
    st.session_state["auto_run"] = run
    st.session_state.setdefault("train_sessions", {})[sid] = {
        "id": sid, "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "source": source,
        "rows": len(clean), "stroke_cases": int(clean["stroke"].sum()), "keys": keys, "times": times,
        "failed": failed, "total": total, "sig": data_signature(clean),
        "param_mode": mode, "params": {a: dict(v) for a, v in params.items()}}
    st.session_state["active_session"] = sid  # show the new session; earlier ones stay available
    st.session_state.pop("auto_session_filter", None)
    st.session_state.pop("auto_selected_model", None)  # snap the picker back to the recommendation
    st.success(f"Training session **{sid}** saved. Earlier sessions are kept separately.")


def detect_task(entries):
    """'regression' if the models report regression metrics, otherwise 'classification'."""
    names = {m for e in entries.values() for m in e["metrics"]}
    return "regression" if names & {"RMSE", "MAE", "R2"} and not names & {"F1", "ROC-AUC"} else "classification"


def recommend_options(task):
    return [OVERALL] + list(METRIC_SPECS[task])


def normalize_metric(values, higher_is_better, bounded):
    """Map {model: raw value} to {model: 0..1, 1 = best}. Missing/NaN values score 0.
    Bounded 0-1 metrics keep their meaning (clipped); unbounded ones (RMSE, MAE) are min-max
    scaled across the models, with all-equal values scoring 1."""
    vals = {k: (float(v) if v is not None and np.isfinite(v) else np.nan) for k, v in values.items()}
    finite = [v for v in vals.values() if np.isfinite(v)]
    out = {}
    for k, v in vals.items():
        if not np.isfinite(v):
            out[k] = 0.0
        elif bounded:
            v = min(max(v, 0.0), 1.0)
            out[k] = v if higher_is_better else 1.0 - v
        else:
            lo, hi = min(finite), max(finite)
            out[k] = 1.0 if hi == lo else ((v - lo) / (hi - lo) if higher_is_better else (hi - v) / (hi - lo))
    return out


def overall_scores(entries, task=None):
    """Weighted mean of normalised metrics (0..1, higher is better) for every model."""
    task = task or detect_task(entries)
    spec = {m: v for m, v in METRIC_SPECS[task].items() if all(m in e["metrics"] for e in entries.values())}
    total = sum(w for w, _, _ in spec.values())
    scores = {a: 0.0 for a in entries}
    for m, (w, higher, bounded) in spec.items():
        norm = normalize_metric({a: e["metrics"][m] for a, e in entries.items()}, higher, bounded)
        for a in entries:
            scores[a] += w / total * norm[a]
    return scores


def rank_models(entries, metric, task=None, scores=None):
    """Algorithms sorted best-first by `metric` or OVERALL (ties broken by ROC-AUC, F1, Recall, R2)."""
    task = task or detect_task(entries)
    if metric == OVERALL:
        primary = scores or overall_scores(entries, task)
    else:
        higher = METRIC_SPECS[task][metric][1]
        primary = {a: (1 if higher else -1) * entries[a]["metrics"][metric] for a in entries}
    tie = [m for m in TIEBREAK if m != metric and all(m in e["metrics"] for e in entries.values())]
    return sorted(entries, key=lambda a: (-primary[a],) + tuple(-entries[a]["metrics"][m] for m in tie))


def render_model_report(name, res):
    section(f"🔍 {name}")
    stats([(k, f"{v:.3f}") for k, v in res["metrics"].items()])
    st.caption(f"Evaluated on {res['n_test']:,} held-out patients.")
    if res.get("params") and res.get("algo") in PARAM_SPECS:
        with st.expander(f"Hyperparameters used ({res.get('param_mode', MODE_DEFAULT)})"):
            p = res["params"]
            st.dataframe(pd.DataFrame(
                [{"Parameter": s["label"], "Value": _fmt_val(hp(res["algo"], p, s["key"])),
                  "Recommended": _fmt_val(s["default"])} for s in PARAM_SPECS[res["algo"]]]
                + [{"Parameter": "Test split", "Value": f"{p.get('test_size', AUTO_TEST_SIZE):.0%}", "Recommended": "20%"},
                   {"Parameter": "Random seed", "Value": str(p.get("seed", AUTO_SEED)), "Recommended": str(AUTO_SEED)}]),
                width="stretch", hide_index=True)
            st.caption(f"Saved with model **{res.get('id', name)}** · Training ID **{res.get('session', '—')}**.")
    c1, c2 = st.columns(2)
    with c1:
        if res.get("cm") is not None:
            fig, ax = plt.subplots(figsize=(4, 3.4))
            sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax,
                        xticklabels=["No Stroke", "Stroke"], yticklabels=["No Stroke", "Stroke"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
            st.pyplot(fig); plt.close(fig)
    with c2:
        if res["importance"] is not None:
            fig, ax = plt.subplots(figsize=(4, 3.4))
            res["importance"].plot.barh(ax=ax, color="#6366f1")
            ax.set_title("Feature importance")
            st.pyplot(fig); plt.close(fig)
    st.download_button("⬇️ Download model (.pkl)", pickle.dumps(res["model"]),
                       file_name=re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") + ".pkl")


def _reset_model_choice():
    st.session_state.pop("auto_selected_model", None)


def render_session_history(sessions):
    """Compact overview of every training session and its recommended model (by Overall Performance)."""
    with st.expander(f"All training sessions ({len(sessions)})"):
        rows = []
        for sid, s_ in sessions.items():
            ent = session_models(sid)
            best = rank_models(ent, OVERALL)[0] if ent else "—"
            rows.append({"Training ID": sid, "Created": s_["created"], "Dataset": s_["source"],
                         "Patients": f"{s_['rows']:,}", "Stroke cases": f"{s_['stroke_cases']:,}",
                         "Parameters": s_.get("param_mode", MODE_DEFAULT),
                         "Models": len(ent), "Recommended (overall)": best})
        st.dataframe(pd.DataFrame(rows[::-1]), width="stretch", hide_index=True)


def render_auto_results(clean):
    section("3 · Results")
    sessions = st.session_state.get("train_sessions", {})
    if not sessions:
        st.info("Press **Train Models** to train and compare every algorithm.")
        return
    sid = session_filter("auto_session_filter")
    state = sessions[sid]
    entries = session_models(sid)
    if not entries:
        st.info(f"Session {sid} has no stored models.")
        return
    render_session_history(sessions)
    if state["sig"] != data_signature(clean):
        st.warning(f"Session {sid} was trained on {state['source']} ({state['rows']:,} patients), which differs "
                   "from the dataset currently loaded. Its results are unchanged; press **Train Models** to start "
                   "a new session on the current data.")
    for algo, err in state["failed"].items():
        st.warning(f"{algo} could not be trained and is not listed: {err}")
    if state.get("params"):
        with st.expander(f"Hyperparameters used in {sid} ({state.get('param_mode', MODE_DEFAULT)})"):
            st.dataframe(selected_params_table(state["params"]), width="stretch", hide_index=True)

    task = detect_task(entries)
    metric = st.selectbox("Recommend the best model by", recommend_options(task), key="auto_metric",
                          on_change=_reset_model_choice, help="Changing this re-ranks the models instantly.")
    st.caption(METRIC_HELP.get(metric, ""))
    scores = overall_scores(entries, task)
    value = (lambda a: scores[a]) if metric == OVERALL else (lambda a: entries[a]["metrics"][metric])
    label = "overall score" if metric == OVERALL else metric
    order = rank_models(entries, metric, task, scores)
    best = order[0]
    runner = f" Runner-up: {order[1]} ({value(order[1]):.3f})." if len(order) > 1 else ""
    st.success(f"🏆 **Recommended: {best}** – best {label} ({value(best):.3f}).{runner}")
    if metric == "Accuracy":
        st.warning("Accuracy rewards models that rarely predict a stroke. Prefer ROC-AUC, F1 or Recall for screening.")
    st.caption(f"Training ID **{sid}** · {state['created']} · {state['source']} · {state.get('param_mode', MODE_DEFAULT).lower()} · "
               f"{len(entries)} models · {state['rows']:,} patients "
               f"({int((1 - AUTO_TEST_SIZE) * 100)}/{int(AUTO_TEST_SIZE * 100)} stratified split, balancing on the "
               f"training set only) · {state['total']:.1f}s total")

    spec = METRIC_SPECS[task]
    cols = list(next(iter(entries.values()))["metrics"])
    table = pd.DataFrame({f"{i}. {a}" + (" ⭐" if a == best else ""):
                          {"Overall": scores[a], **entries[a]["metrics"],
                           "Train time (s)": state["times"].get(a, float("nan"))}
                          for i, a in enumerate(order, 1)}).T
    table.index.name = "Rank · Model"
    shade = ["Overall"] + [m for m in cols if spec.get(m, (0, True))[1]]
    st.dataframe(table.style.format({**{m: "{:.3f}" for m in ["Overall"] + cols}, "Train time (s)": "{:.1f}"})
                 .background_gradient(cmap="Purples", subset=shade, axis=0), width="stretch")
    chart = [m for m in cols if spec.get(m, (0, True, False))[2]]  # bounded 0-1 metrics share one axis
    st.bar_chart(table[chart], color=CHART_COLORS[:len(chart)])
    with st.expander("How is Overall Performance calculated?"):
        st.dataframe(pd.DataFrame([{"Metric": m, "Weight": f"{w:.0%}",
                                    "Direction": "higher is better" if hi else "lower is better",
                                    "Normalisation": "used as-is (0–1)" if b else "min–max across models"}
                                   for m, (w, hi, b) in spec.items()]), width="stretch", hide_index=True)
        st.caption("Each metric is scaled to 0–1 (1 = best), multiplied by its weight and summed, so the score "
                   "also lies in 0–1. Accuracy has the lowest weight because it is inflated by the ~95% "
                   "no-stroke majority. Scores compare the models in this run; they are not absolute quality.")

    section("4 · Choose a model")
    chosen = st.selectbox(
        "Model to inspect and use for predictions", order, key="auto_selected_model",
        format_func=lambda a: f"{a}{' ⭐ recommended' if a == best else ''} – {label} {value(a):.3f}")
    key = state["keys"][chosen]
    st.session_state["last_trained"] = key  # Predict page defaults to the model chosen here
    st.caption(f"The Predict page will pre-select **{key}**." if chosen != best
               else f"The Predict page will pre-select the recommended model (**{key}**).")
    render_model_report(key, entries[chosen])


def selected_params_table(params):
    """One row per algorithm: the hyperparameters that will be (or were) used."""
    return pd.DataFrame([{
        "Algorithm": a,
        "Hyperparameters": describe_params(a, params[a]),
        "Class imbalance": _fmt_val(hp(a, params[a], "imbalance")),
        "Preprocessing": AUTO_PREPROCESSING.get(a, "Label encoding"),
        "Changed from default": ", ".join(changed_params(a, params[a])) or "—"} for a in ALGOS])


def _reset_custom_params():
    for k in [k for k in st.session_state if k.startswith("hp_")]:
        del st.session_state[k]  # widgets fall back to their recommended defaults


def render_algo_controls(algo):
    """Widgets for one algorithm's hyperparameters. Returns the raw values; defaults are never mutated."""
    vals = {}
    for s in PARAM_SPECS[algo]:
        k = f"hp_{algo}_{s['key']}"
        if s["kind"] == "choice":
            vals[s["key"]] = st.selectbox(s["label"], s["options"], index=s["options"].index(s["default"]),
                                          key=k, help=s.get("help"), format_func=_fmt_val)
        else:
            vals[s["key"]] = st.number_input(s["label"], min_value=s["lo"], max_value=s["hi"], value=s["default"],
                                             step=s["step"], format=s.get("fmt"), key=k, help=s.get("help"))
    return vals


def render_parameter_section(n_rows):
    """Choose recommended or custom hyperparameters. Returns (mode, params per algorithm, validation errors)."""
    mode = st.radio("Model parameters", [MODE_DEFAULT, MODE_CUSTOM], horizontal=True, key="param_mode",
                    help="Custom values apply only to the next training session; the recommended defaults are never changed.")
    if mode == MODE_DEFAULT:
        st.caption("Using the recommended, curated hyperparameters for every algorithm.")
        return mode, {a: dict(DEFAULT_PARAMS[a]) for a in ALGOS}, []
    with st.expander("Customize hyperparameters", expanded=True):
        st.button("↩️ Reset all to recommended", on_click=_reset_custom_params)
        raw = {}
        for tab, algo in zip(st.tabs(ALGOS), ALGOS):
            with tab:
                raw[algo] = render_algo_controls(algo)
    n_train = int(n_rows * (1 - AUTO_TEST_SIZE))
    errors = [e for a in ALGOS for e in validate_params(a, raw[a], n_train)]
    if errors:
        return mode, raw, errors
    return mode, {a: coerce_params(a, raw[a]) for a in ALGOS}, []


def page_auto_train():
    hero("🚀 Upload & Train", "Upload a dataset, train every algorithm with tuned settings in one click, and pick the best model.")

    section("1 · Dataset")
    file = st.file_uploader("Drop a CSV file here", type="csv", key="auto_upload")
    if file is not None:
        sig = (file.name, file.size, getattr(file, "file_id", None))
        if st.session_state.get("auto_upload_sig") != sig:  # parse once per upload, not on every rerun
            try:
                st.session_state["uploaded_df"] = read_uploaded_csv(file)
                st.session_state["auto_upload_sig"] = sig
                st.success(f"Loaded {file.name}")
            except Exception as e:
                st.error(f"Error processing file: {e}")
                return
    raw = active_dataset()
    if raw is None:
        st.info("Upload a CSV to get started. It needs these columns: " + ", ".join(FEATURES + ["stroke"]) + ".")
        return
    st.caption("Using the **uploaded** dataset." if "uploaded_df" in st.session_state
               else "Using the **bundled** dataset.")
    stroke = pd.to_numeric(raw["stroke"], errors="coerce") if "stroke" in raw else None
    stats([("Rows", f"{len(raw):,}"), ("Columns", raw.shape[1]), ("Missing values", int(raw.isna().sum().sum())),
           ("Stroke cases", f"{int(stroke.sum()):,}" if stroke is not None else "—")])
    with st.expander("Preview & column types"):
        st.dataframe(raw.head(20), width="stretch", hide_index=True)
        st.dataframe(pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum()}), width="stretch")

    clean, errors, warnings = prepare_training_data(raw)
    for msg in errors:
        st.error(msg)
    if clean is None:
        return
    for msg in warnings:
        st.warning(msg)
    n_pos = int(clean["stroke"].sum())
    st.caption(f"✅ {len(clean):,} patients ready for training ({n_pos:,} stroke / {len(clean) - n_pos:,} no stroke).")

    section("2 · Train")
    mode, params, param_errors = render_parameter_section(len(clean))
    for msg in param_errors:
        st.error(msg)
    if param_errors:
        st.warning("Fix the parameters above to enable training.")
    else:
        with st.expander(f"What will be trained – {mode.lower()}", expanded=mode == MODE_CUSTOM):
            st.dataframe(selected_params_table(params), width="stretch", hide_index=True)
            st.caption("Shared steps: `Id` dropped, incomplete rows removed, stratified split before any balancing "
                       "(no leakage). Recommended settings are curated defaults, not tuned on your data. "
                       "These exact values are saved with every model and its Training ID.")
    if st.button("🚀 Train Models", type="primary", width="stretch", disabled=bool(param_errors)):
        sig = st.session_state.get("auto_upload_sig")
        source = (sig[0] if sig else "uploaded file") if "uploaded_df" in st.session_state else "bundled dataset"
        run_auto_training(clean, source, params, mode)
    render_auto_results(clean)


# ───────────────────────── Navigation ─────────────────────────
PAGES = {"🏠 Home": page_home, "🚀 Upload & Train": page_auto_train,
         "🔮 Predict": page_predict, "📊 Performance": page_performance, "📈 Explore": page_charts}
init_registry()
st.sidebar.title("Stroke Prediction")
PAGES[st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")]()
