import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱", layout="wide")

DEFAULT_CSV = "Mobile_Price_Range_100_Records.csv"
TARGET = "Price_Range"
LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}

st.title("📱 Mobile Price Range Prediction")
st.caption("Random Forest classifier that predicts a phone's price category from its specifications.")

# ---------------------------------------------------------------- Data loading
st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type="csv")

if uploaded is not None:
    df = pd.read_csv(uploaded)
elif os.path.exists(DEFAULT_CSV):
    df = pd.read_csv(DEFAULT_CSV)
else:
    st.warning(
        f"Place **{DEFAULT_CSV}** in the same folder as app.py, or upload a CSV from the sidebar."
    )
    st.stop()

if TARGET not in df.columns:
    st.error(f"The dataset must contain a '{TARGET}' column.")
    st.stop()

# Basic cleaning
df = df.drop_duplicates()
df = df.fillna(df.mean(numeric_only=True))

st.sidebar.header("Model settings")
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
n_estimators = st.sidebar.slider("Number of trees", 10, 500, 100, 10)
random_state = st.sidebar.number_input("Random state", value=42, step=1)

# ---------------------------------------------------------------- Training
X = df.drop(TARGET, axis=1)
y = df[TARGET]


@st.cache_resource(show_spinner="Training model...")
def train_model(X, y, test_size, n_estimators, random_state):
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


model, X_train, X_test, y_train, y_test = train_model(
    X, y, test_size, n_estimators, int(random_state)
)
y_pred = model.predict(X_test)

# ---------------------------------------------------------------- Tabs
tab_data, tab_eval, tab_feat, tab_predict = st.tabs(
    ["📊 Data", "✅ Evaluation", "⭐ Feature Importance", "🔮 Predict"]
)

# ---- Data tab
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isnull().sum().sum()))

    st.subheader("First five records")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Descriptive statistics")
    st.dataframe(df.describe(), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Price range distribution")
        counts = df[TARGET].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar([LABELS.get(i, str(i)) for i in counts.index], counts.values, color="#4C78A8")
        ax.set_xlabel("Price range")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with col_b:
        st.subheader("Correlation heatmap")
        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax)
        st.pyplot(fig)

# ---- Evaluation tab
with tab_eval:
    st.subheader("Model performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Confusion matrix")
        classes = sorted(y.unique())
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        names = [LABELS.get(c, str(c)) for c in classes]
        fig, ax = plt.subplots()
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45)
        ax.set_yticklabels(names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        st.pyplot(fig)

    with col_b:
        st.subheader("Classification report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

# ---- Feature importance tab
with tab_feat:
    st.subheader("Which specifications matter most?")
    importance = (
        pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
    )
    fig, ax = plt.subplots()
    ax.barh(importance.index, importance.values, color="#F58518")
    ax.set_xlabel("Importance")
    st.pyplot(fig)
    st.success(f"Most important feature: **{importance.idxmax()}**")

# ---- Prediction tab
with tab_predict:
    st.subheader("Predict the price range of a new phone")

    # Defaults taken from Task 14 of the exercise
    defaults = {
        "Battery_Power": 4000,
        "RAM": 6000,
        "Internal_Memory": 128,
        "Screen_Height": 1600,
        "Screen_Width": 720,
        "Camera": 48,
        "Processor_Speed": 2.4,
        "4G": 1,
        "5G": 1,
    }

    inputs = {}
    cols = st.columns(3)
    for i, feature in enumerate(X.columns):
        with cols[i % 3]:
            default = defaults.get(feature, float(X[feature].median()))
            if feature in ("4G", "5G"):
                inputs[feature] = st.selectbox(
                    feature, [0, 1], index=int(default), format_func=lambda v: "Yes" if v else "No"
                )
            elif pd.api.types.is_float_dtype(X[feature]):
                inputs[feature] = st.number_input(feature, value=float(default), step=0.1)
            else:
                inputs[feature] = st.number_input(feature, value=int(default), step=1)

    if st.button("Predict price range", type="primary"):
        new_phone = pd.DataFrame([inputs], columns=X.columns)
        pred = int(model.predict(new_phone)[0])
        proba = model.predict_proba(new_phone)[0]

        st.success(f"Predicted class: **{pred}** → **{LABELS.get(pred, 'Unknown')}**")

        proba_df = pd.DataFrame(
            {"Category": [LABELS.get(int(c), str(c)) for c in model.classes_], "Probability": proba}
        ).set_index("Category")
        st.bar_chart(proba_df)
