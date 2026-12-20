import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Promotion Predictor", page_icon="📈", layout="wide")
st.title("📈 Promotion Predictor (Logistic Regression)")
st.caption("Predicts whether an employee is promoted from experience and performance score.")

FEATURES = ["Experience_Years", "Performance_Score"]
TARGET = "Promoted"


@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv("Salary_Increment_Dataset.csv")


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.25, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)
C = st.sidebar.number_input("Regularization C", value=1.0, min_value=0.01, step=0.1)

df = pd.read_csv(uploaded) if uploaded else load_default()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()

df = df.dropna(subset=FEATURES + [TARGET])

# ---------------- Data ----------------
tab_data, tab_model, tab_predict = st.tabs(["Data", "Model", "Predict"])

with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Promoted", int(df[TARGET].sum()))
    c3.metric("Not promoted", int((df[TARGET] == 0).sum()))
    st.dataframe(df, use_container_width=True)

    fig, ax = plt.subplots()
    colors = df[TARGET].map({0: "tab:red", 1: "tab:green"})
    ax.scatter(df["Experience_Years"], df["Performance_Score"], c=colors, alpha=0.7)
    ax.set_xlabel("Experience (years)")
    ax.set_ylabel("Performance score")
    ax.set_title("Green = promoted, Red = not promoted")
    st.pyplot(fig)

# ---------------- Train ----------------
X = df[FEATURES]
y = df[TARGET]

stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state), stratify=stratify
)

model = LogisticRegression(C=C, max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

with tab_model:
    st.subheader("Test-set performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.3f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.3f}")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["Not promoted", "Promoted"]).plot(
        ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)

    coef = pd.DataFrame(
        {"Feature": FEATURES, "Coefficient": model.coef_[0]}
    )
    st.subheader("Coefficients")
    st.dataframe(coef, use_container_width=True)

# ---------------- Predict ----------------
with tab_predict:
    st.subheader("Predict for one employee")
    p1, p2 = st.columns(2)
    exp = p1.number_input(
        "Experience (years)", 0.0, 50.0, float(df["Experience_Years"].median()), 0.1
    )
    perf = p2.number_input(
        "Performance score", 0.0, 10.0, float(df["Performance_Score"].median()), 0.1
    )

    if st.button("Predict"):
        row = pd.DataFrame([[exp, perf]], columns=FEATURES)
        pred = model.predict(row)[0]
        prob = model.predict_proba(row)[0, 1]
        if pred == 1:
            st.success(f"Likely to be PROMOTED (probability {prob:.1%})")
        else:
            st.warning(f"Unlikely to be promoted (probability {prob:.1%})")

    st.subheader("Batch prediction")
    batch = st.file_uploader("Upload CSV with Experience_Years & Performance_Score", type="csv", key="batch")
    if batch:
        bdf = pd.read_csv(batch)
        if all(c in bdf.columns for c in FEATURES):
            bdf["Prediction"] = np.where(model.predict(bdf[FEATURES]) == 1, "Promoted", "Not promoted")
            bdf["Promotion_Probability"] = model.predict_proba(bdf[FEATURES])[:, 1].round(3)
            st.dataframe(bdf, use_container_width=True)
            st.download_button("Download results", bdf.to_csv(index=False), "predictions.csv", "text/csv")
        else:
            st.error(f"CSV must contain columns: {FEATURES}")
