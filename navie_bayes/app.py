import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Review Sentiment", page_icon="💬", layout="wide")
st.title("💬 Product Review Sentiment (Naive Bayes)")
st.caption("Classifies product reviews as positive or negative using TF-IDF + Multinomial Naive Bayes.")

LABELS = ["Negative", "Positive"]


@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv("product_dataset.csv")


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.25, 0.05)
random_state = st.sidebar.number_input("Random state", value=42, step=1)
use_bigrams = st.sidebar.checkbox("Use bigrams (1-2 word phrases)", value=True)
remove_stop = st.sidebar.checkbox("Remove English stop words", value=True)
alpha = st.sidebar.number_input("Smoothing alpha", value=1.0, min_value=0.01, step=0.1)

raw = pd.read_csv(uploaded) if uploaded else load_default()

if not {"review", "sentiment"}.issubset(raw.columns):
    st.error("Dataset must contain 'review' and 'sentiment' columns.")
    st.stop()

# ---------------- Cleaning ----------------
df = raw.dropna(subset=["review", "sentiment"]).copy()
df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
df = df[df["review"] != ""]

n_dupes = int(df.duplicated().sum())
df = df.drop_duplicates()

conflicts = df.groupby("review")["sentiment"].nunique()
conflicting = conflicts[conflicts > 1].index
n_conflicts = len(conflicting)
df = df[~df["review"].isin(conflicting)].reset_index(drop=True)

if not set(df["sentiment"].unique()).issubset({"positive", "negative"}):
    st.error("Only 'positive' and 'negative' sentiment labels are allowed.")
    st.stop()
if df["sentiment"].nunique() != 2 or df["sentiment"].value_counts().min() < 2:
    st.error("Need at least 2 reviews in each of the positive and negative classes.")
    st.stop()

df["sentiment_num"] = df["sentiment"].map({"negative": 0, "positive": 1})

tab_data, tab_model, tab_predict = st.tabs(["Data", "Model", "Predict"])

# ---------------- Data ----------------
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original rows", len(raw))
    c2.metric("After cleaning", len(df))
    c3.metric("Duplicates removed", n_dupes)
    c4.metric("Conflicting reviews removed", n_conflicts)

    st.dataframe(df[["review", "sentiment"]], use_container_width=True)

    pos = int((df["sentiment"] == "positive").sum())
    neg = int((df["sentiment"] == "negative").sum())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie([pos, neg], labels=["Positive", "Negative"], autopct="%1.1f%%",
           colors=["tab:green", "tab:red"])
    ax.set_title("Positive vs Negative Reviews")
    st.pyplot(fig)

# ---------------- Train ----------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["review"], df["sentiment_num"],
    test_size=test_size, random_state=int(random_state), stratify=df["sentiment_num"],
)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2) if use_bigrams else (1, 1),
    stop_words="english" if remove_stop else None,
)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

model = MultinomialNB(alpha=alpha)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------- Model ----------------
with tab_model:
    st.caption(
        f"Trained on {len(X_train_text)} reviews, tested on {len(X_test_text)}. "
        f"Vocabulary size: {len(vectorizer.vocabulary_)}."
    )
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues")
        ax.set_title("Naive Bayes - Confusion Matrix")
        st.pyplot(fig)
    with right:
        st.subheader("Classification report")
        report = classification_report(
            y_test, y_pred, labels=[0, 1], target_names=LABELS,
            output_dict=True, zero_division=0,
        )
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    st.subheader("Most indicative words")
    names = np.array(vectorizer.get_feature_names_out())
    diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    order = np.argsort(diff)
    t1, t2 = st.columns(2)
    t1.write("**Positive**")
    t1.write(", ".join(names[order[::-1][:15]]))
    t2.write("**Negative**")
    t2.write(", ".join(names[order[:15]]))

    st.subheader("Actual vs. predicted (first 10 test reviews)")
    st.dataframe(
        pd.DataFrame({
            "Review": X_test_text.to_numpy(),
            "Actual": pd.Series(y_test.to_numpy()).map(dict(enumerate(LABELS))),
            "Predicted": pd.Series(y_pred).map(dict(enumerate(LABELS))),
        }).head(10),
        use_container_width=True,
    )


def classify(texts):
    vec = vectorizer.transform(texts)
    preds = model.predict(vec)
    probs = model.predict_proba(vec)
    return preds, probs


# ---------------- Predict ----------------
with tab_predict:
    st.subheader("Classify a review")
    text = st.text_area(
        "Review text",
        "The product is easy to use and the quality is excellent",
    )
    if st.button("Predict"):
        if not text.strip():
            st.warning("Please enter a review.")
        else:
            preds, probs = classify([text])
            label = LABELS[int(preds[0])]
            (st.success if preds[0] == 1 else st.error)(f"Prediction: **{label} review**")
            st.dataframe(
                pd.DataFrame({"Class": LABELS, "Probability": probs[0].round(3)}),
                use_container_width=True,
            )

    st.subheader("Batch: one review per line")
    batch_text = st.text_area(
        "Reviews",
        "The battery is excellent and the phone works very well\n"
        "The product is broken and the quality is terrible\n"
        "Delivery was quick and I am happy with the purchase\n"
        "Very slow performance and poor design",
        height=140,
    )
    if st.button("Predict all"):
        lines = [l.strip() for l in batch_text.splitlines() if l.strip()]
        if lines:
            preds, probs = classify(lines)
            st.dataframe(
                pd.DataFrame({
                    "Review": lines,
                    "Sentiment": [LABELS[int(p)] for p in preds],
                    "Positive probability": probs[:, 1].round(3),
                }),
                use_container_width=True,
            )
