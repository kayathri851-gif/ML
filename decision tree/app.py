import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Diabetes Classifier", page_icon="🩺", layout="wide")
st.title("🩺 Diabetes Classifier (Decision Tree)")
st.warning(
    "Educational demo only. The dataset is synthetic classroom data and this "
    "model must not be used for medical diagnosis or decisions."
)

TARGET = "Outcome"
ZERO_CHECK_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
CLASS_NAMES = ["No Diabetes", "Diabetes"]


@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv("diabetes_classification.csv")


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy", "log_loss"])
max_depth = st.sidebar.slider("Max depth", 1, 10, 4)
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)

df = pd.read_csv(uploaded) if uploaded else load_default()

if TARGET not in df.columns:
    st.error(f"Dataset must contain an '{TARGET}' column.")
    st.stop()

df = df.dropna(subset=[TARGET])
FEATURES = [c for c in df.columns if c != TARGET]
df = df.dropna(subset=FEATURES)

tab_data, tab_model, tab_tree, tab_predict = st.tabs(
    ["Data", "Model", "Tree", "Predict"]
)

# ---------------- Data ----------------
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df))
    c2.metric("Features", len(FEATURES))
    c3.metric("Duplicates", int(df.duplicated().sum()))
    c4.metric("Missing values", int(df.isnull().sum().sum()))

    st.dataframe(df, use_container_width=True)
    st.subheader("Statistical summary")
    st.dataframe(df.describe(), use_container_width=True)

    zero_cols = [c for c in ZERO_CHECK_COLS if c in df.columns]
    if zero_cols:
        st.subheader("Zero values in measurement columns")
        st.dataframe((df[zero_cols] == 0).sum().rename("Zero count"))

    left, right = st.columns(2)
    with left:
        st.subheader("Class distribution")
        counts = df[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar([CLASS_NAMES[int(i)] for i in counts.index], counts.values,
               color=["tab:blue", "tab:red"][: len(counts)])
        ax.set_ylabel("Count")
        st.pyplot(fig)
    with right:
        st.subheader("Correlation heatmap")
        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots()
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_yticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im)
        st.pyplot(fig)

# ---------------- Train ----------------
X = df[FEATURES]
y = df[TARGET].astype(int)

stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state), stratify=stratify
)

model = DecisionTreeClassifier(
    criterion=criterion, max_depth=max_depth, random_state=int(random_state)
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------- Model ----------------
with tab_model:
    st.caption(f"Trained on {len(X_train)} records, tested on {len(X_test)}.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.3f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.3f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues")
        ax.set_title("Decision Tree - Confusion Matrix")
        st.pyplot(fig)
    with right:
        st.subheader("Classification report")
        report = classification_report(
            y_test, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
            output_dict=True, zero_division=0,
        )
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    st.subheader("Feature importance")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots()
    ax.barh(imp.index, imp.values)
    ax.set_xlabel("Importance")
    st.pyplot(fig)

    st.subheader("Actual vs. predicted")
    st.dataframe(
        pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": y_pred}),
        use_container_width=True,
    )

# ---------------- Tree ----------------
with tab_tree:
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model, feature_names=FEATURES, class_names=CLASS_NAMES,
        filled=True, fontsize=8, ax=ax,
    )
    st.pyplot(fig)

# ---------------- Predict ----------------
with tab_predict:
    st.subheader("Predict for a sample patient (demo only)")
    defaults = {
        "Pregnancies": 2, "Glucose": 125, "BloodPressure": 74, "SkinThickness": 25,
        "Insulin": 90, "BMI": 28.5, "DiabetesPedigreeFunction": 0.35, "Age": 35,
    }
    values = {}
    cols = st.columns(4)
    for i, f in enumerate(FEATURES):
        default = float(defaults.get(f, df[f].median()))
        values[f] = cols[i % 4].number_input(f, value=default)

    if st.button("Predict"):
        row = pd.DataFrame([values], columns=FEATURES)
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0]
        label = "Diabetes (class 1)" if pred == 1 else "No Diabetes (class 0)"
        (st.error if pred == 1 else st.success)(f"Prediction: **{label}**")
        st.dataframe(
            pd.DataFrame({
                "Class": [CLASS_NAMES[int(c)] for c in model.classes_],
                "Probability": proba.round(3),
            }),
            use_container_width=True,
        )
        st.caption("Model demonstration only, not a health assessment.")
