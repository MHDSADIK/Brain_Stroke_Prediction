"""
Brain Stroke Prediction (Streamlit)
Run:  streamlit run streamlit_app.py
"""
from pathlib import Path
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
ALGOS = ["Random Forest", "Bagging", "Gradient Boosting", "Logistic Regression"]
IMBALANCE = ["Up-sample stroke cases (training set only)", "Class weights", "None"]
# Cross-filter: which settings each algorithm actually uses
USES = {
    "Random Forest": {"trees", "depth", "class_weights"},
    "Bagging": {"trees"},
    "Gradient Boosting": {"trees", "depth"},
    "Logistic Regression": {"class_weights"},
}


def validate_model_id(raw_id, existing):
    """Return (clean_id, error). Blank id is allowed (auto-named later)."""
    mid = " ".join(raw_id.split())
    if not mid:
        return "", None
    if not re.fullmatch(r"[A-Za-z0-9 _.\-]+", mid):
        return mid, "Use only letters, numbers, spaces, '_', '-' and '.'."
    if mid.lower() in {k.lower() for k in existing}:
        return mid, f"ID '{mid}' is already used – choose a different one."
    return mid, None

def model_label(key, entry):
    """Dropdown label = algorithm name + unique ID (no repeat if the ID already starts with it)."""
    algo = entry.get("algo", "")
    return key if not algo or key.lower().startswith(algo.lower()) else f"{algo} · {key}"

def imbalance_options(algo):
    return [o for o in IMBALANCE if o != "Class weights" or "class_weights" in USES[algo]]


def build_model(algo, p):
    cw = "balanced" if p["imbalance"] == "Class weights" else None
    depth = p["max_depth"] or None
    if algo == "Random Forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=depth,
                                      class_weight=cw, random_state=p["seed"], n_jobs=-1)
    if algo == "Bagging":
        return BaggingClassifier(n_estimators=p["n_estimators"], random_state=p["seed"])
    if algo == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"] or 3,
                                          random_state=p["seed"])
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=cw))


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
    proba = model.predict_proba(X_te.values)[:, 1]
    est = model[-1] if hasattr(model, "steps") else model
    imp = getattr(est, "feature_importances_", None)
    if imp is None and hasattr(est, "coef_"):
        imp = np.abs(est.coef_[0])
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
    c[0].markdown(card("🏋️ Train", "Pick an algorithm, tune its settings, handle class imbalance and train in one click."), unsafe_allow_html=True)
    c[1].markdown(card("🔮 Predict", "Enter a patient's details and get an instant result from any trained model."), unsafe_allow_html=True)
    c[2].markdown(card("📊 Compare", "See accuracy, recall, F1, ROC-AUC and confusion matrices side by side."), unsafe_allow_html=True)
    st.info("Educational project only – not a medical diagnosis tool.")


def page_dataset():
    hero("📁 Dataset", "Upload your own CSV or explore the bundled one. Uploaded data is also used for training.")
    file = st.file_uploader("Drop a CSV file here", type="csv")
    if file is not None:
        try:
            st.session_state["uploaded_df"] = pd.read_csv(file, encoding="unicode_escape")
            st.success(f"Loaded {file.name}")
        except Exception as e:
            st.error(f"Error processing file: {e}")
            return
    df = active_dataset()
    if df is None:
        st.info("Upload a CSV to get started.")
        return
    stats([("Rows", f"{len(df):,}"), ("Columns", df.shape[1]), ("Missing values", int(df.isna().sum().sum())),
           ("Stroke cases", f"{int(df['stroke'].sum()):,}" if "stroke" in df else "—")])
    section("Preview")
    st.dataframe(df.head(20), width="stretch", hide_index=True)
    with st.expander("Column types"):
        st.dataframe(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum()}), width="stretch")


def page_train():
    hero("🏋️ Train a Model", "Choose an algorithm and settings, then train on the active dataset.")
    raw = active_dataset()
    if raw is None:
        st.error("No dataset found. Upload one on the Dataset page.")
        return
    missing = [c for c in FEATURES + ["stroke"] if c not in raw.columns]
    if missing:
        st.error(f"Dataset is missing required columns: {missing}")
        return

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        section("⚙️ Settings")
        algo = st.selectbox("Algorithm", ALGOS)
        imbalance = st.selectbox("Class imbalance handling", imbalance_options(algo))
        test_size = st.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
        seed = st.number_input("Random seed", 0, 9999, 42)
        n_est, depth = 100, 0
        if "trees" in USES[algo]:
            n_est = st.slider("Number of trees / estimators", 10, 500, 100, 10)
        if "depth" in USES[algo]:
            depth = st.slider("Max depth (0 = default)", 0, 30, 0)
        model_id, id_error = validate_model_id(
            st.text_input("Model ID (optional, must be unique)", max_chars=40, placeholder="e.g. rf-depth3-v1"),
            st.session_state["registry"])
        if id_error:
            st.error(id_error)
        go = st.button("🚀 Train model", width="stretch", disabled=bool(id_error))

    with right:
        if go:
            p = dict(n_estimators=n_est, max_depth=depth, test_size=test_size, seed=int(seed), imbalance=imbalance)
            with st.spinner("Training…"):
                res = train_and_evaluate(raw, algo, p)
            name, n = model_id, 1
            while not name:
                cand = f"{algo} · trained #{n}"
                name = cand if cand.lower() not in {k.lower() for k in st.session_state["registry"]} else ""
                n += 1
            res["id"] = name
            st.session_state["registry"][name] = res
            st.session_state["last_trained"] = name
        name = st.session_state.get("last_trained")
        res = st.session_state["registry"].get(name) if name else None
        if res is None:
            st.markdown(card("No model trained yet", "Adjust the settings on the left and press <b>Train model</b>."),
                        unsafe_allow_html=True)
            return
        section(f"✅ {name}")
        stats([(k, f"{v:.3f}") for k, v in res["metrics"].items()][:4])
        st.caption(f"Evaluated on {res['n_test']:,} held-out patients · ROC-AUC {res['metrics']['ROC-AUC']:.3f}")
        c1, c2 = st.columns(2)
        with c1:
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


def page_predict():
    hero("🔮 Predict", "Enter patient details and choose which model to use.")
    reg = st.session_state["registry"]
    if not reg:
        st.error("No models yet – train one on the Train Model page.")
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
        score = float(model.predict_proba(x)[0][1])
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return
    msg = ("⚠️ Stroke risk detected" if pred else "✅ No stroke predicted") + f" — model: {choice}"
    (st.error if pred else st.success)(msg)
    st.progress(min(max(score, 0.0), 1.0), text=f"Model stroke score: {score:.0%}")
    st.caption("Scores are not calibrated real-world probabilities because training data is class-balanced.")
    if legacy_id:
        st.warning("This pickle was trained with the `Id` column (data leakage). Retrain it on the Train Model page.")


def page_performance():
    hero("📊 Performance", "Compare every model trained in this session.")
    scored = {k: v for k, v in st.session_state["registry"].items() if v["metrics"]}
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


# ───────────────────────── Navigation ─────────────────────────
PAGES = {"🏠 Home": page_home, "📁 Dataset": page_dataset, "🏋️ Train Model": page_train,
         "🔮 Predict": page_predict, "📊 Performance": page_performance, "📈 Explore": page_charts}
init_registry()
st.sidebar.title("Stroke Prediction")
PAGES[st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")]()
