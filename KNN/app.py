import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="wide")
st.title("🍎🍊 Fruit Classifier (KNN)")
st.caption("Classifies a fruit as Apple or Orange from its weight and size.")

FEATURES = ["Weight_g", "Size_cm"]
TARGET = "Fruit"


@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv("Fruit_dataset.csv")


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")
k = st.sidebar.slider("Number of neighbors (k)", 1, 15, 3)
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)

df = pd.read_csv(uploaded) if uploaded else load_default()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()

# ---------------- Cleaning ----------------
n_dupes = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
for col in FEATURES:
    df[col] = df[col].fillna(df[col].median())
df[TARGET] = df[TARGET].fillna(df[TARGET].mode()[0]).astype(str)

classes = sorted(df[TARGET].unique().tolist())

tab_data, tab_model, tab_predict = st.tabs(["Data", "Model", "Predict"])

# ---------------- Data ----------------
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Duplicates removed", n_dupes)
    c3.metric("Classes", ", ".join(classes))

    st.dataframe(df, use_container_width=True)
    st.subheader("Summary statistics")
    st.dataframe(df.describe(), use_container_width=True)
    st.subheader("Class counts")
    st.bar_chart(df[TARGET].value_counts())

    fig, ax = plt.subplots()
    palette = {"Apple": "tab:red", "Orange": "tab:orange"}
    for name, grp in df.groupby(TARGET):
        ax.scatter(grp["Weight_g"], grp["Size_cm"], label=name,
                   color=palette.get(name), alpha=0.8, s=50)
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.set_title("Fruit Weight vs. Size")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

# ---------------- Train ----------------
X = df[FEATURES]
y = df[TARGET]

counts = y.value_counts()
stratify = y if len(counts) > 1 and counts.min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state), stratify=stratify
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

# ---------------- Model ----------------
with tab_model:
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")
    st.caption(f"Trained on {len(X_train)} records, tested on {len(X_test)}.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Reds")
        ax.set_title("KNN - Confusion Matrix")
        st.pyplot(fig)
    with right:
        st.subheader("Classification report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    st.subheader("Actual vs. predicted (first 10 test records)")
    st.dataframe(
        pd.DataFrame({"Actual Fruit": y_test.to_numpy(), "Predicted Fruit": y_pred}).head(10),
        use_container_width=True,
    )

# ---------------- Predict ----------------
with tab_predict:
    st.subheader("Predict a new fruit")
    p1, p2 = st.columns(2)
    weight = p1.number_input("Weight (g)", 1.0, 1000.0, 145.0, 1.0)
    size = p2.number_input("Size (cm)", 0.1, 50.0, 6.7, 0.1)

    if st.button("Predict"):
        new_fruit = pd.DataFrame([[weight, size]], columns=FEATURES)
        scaled = scaler.transform(new_fruit)
        pred = knn.predict(scaled)[0]
        proba = knn.predict_proba(scaled)[0]
        st.success(f"Predicted fruit: **{pred}**")
        st.dataframe(
            pd.DataFrame({"Class": knn.classes_, "Probability": proba.round(3)}),
            use_container_width=True,
        )

    st.subheader("Batch prediction")
    batch = st.file_uploader(
        "Upload CSV with Weight_g & Size_cm", type="csv", key="batch"
    )
    if batch:
        bdf = pd.read_csv(batch)
        if all(c in bdf.columns for c in FEATURES):
            bdf["Predicted_Fruit"] = knn.predict(scaler.transform(bdf[FEATURES]))
            st.dataframe(bdf, use_container_width=True)
            st.download_button(
                "Download results", bdf.to_csv(index=False), "fruit_predictions.csv", "text/csv"
            )
        else:
            st.error(f"CSV must contain columns: {FEATURES}")
