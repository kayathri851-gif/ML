
# Product Review Sentiment Classification using Naive Bayes

# Task 1 - Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Task 2 - Load Dataset

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "product_reviews_dataset.csv")

print("Dataset loaded successfully!")


# Task 3 - Display Dataset

print("\nFirst 5 Records:")
print(df.head())

print("\nLast 5 Records:")
print(df.tail())


# Task 4 - Understand Dataset

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# Task 5 - Check and Handle Missing Values

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df = df.dropna(subset=["review", "sentiment"]).copy()

df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = (
    df["sentiment"].astype(str).str.strip().str.lower()
)

df = df[df["review"] != ""]


# Task 6 - Remove Duplicate Records

print("\nDuplicate Records Before Cleaning:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicate Records After Cleaning:")
print(df.duplicated().sum())


# Task 7 - Check Conflicting Sentiment Labels

conflicts = df.groupby("review")["sentiment"].nunique()

conflicting_reviews = conflicts[conflicts > 1].index

print("\nReviews With Conflicting Labels:", len(conflicting_reviews))

df = df[~df["review"].isin(conflicting_reviews)].copy()

df = df.reset_index(drop=True)

print("\nDataset Shape After Cleaning:", df.shape)


# Task 8 - Check Sentiment Categories

print("\nSentiment Categories:")
print(df["sentiment"].unique())

print("\nSentiment Counts:")
print(df["sentiment"].value_counts())

if not set(df["sentiment"].unique()).issubset({"positive", "negative"}):
    raise ValueError("Only positive and negative labels are allowed.")

if df["sentiment"].nunique() != 2:
    raise ValueError("Both positive and negative reviews are required.")

if df["sentiment"].value_counts().min() < 2:
    raise ValueError("Not enough records in each sentiment class.")


# Task 9 - Convert Sentiment Labels into Numbers

df["sentiment_num"] = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

print("\nConverted Labels:")
print(df[["review", "sentiment", "sentiment_num"]].head())


# Task 10 - Visualize Sentiment Distribution

positive_reviews = (df["sentiment"] == "positive").sum()
negative_reviews = (df["sentiment"] == "negative").sum()

print("\nTotal Reviews:", len(df))
print("Positive Reviews:", positive_reviews)
print("Negative Reviews:", negative_reviews)

plt.figure(figsize=(6, 5))

plt.pie(
    [positive_reviews, negative_reviews],
    labels=["Positive", "Negative"],
    autopct="%1.1f%%"
)

plt.title("Positive vs Negative Reviews")
plt.show()


# Task 11 - Separate Features and Target

X = df["review"]
y = df["sentiment_num"]

print("\nReview Features:")
print(X.head())

print("\nTarget Labels:")
print(y.head())


# Task 12 - Split Dataset

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining Reviews:", len(X_train_text))
print("Testing Reviews:", len(X_test_text))


# Task 13 - TF-IDF Feature Extraction

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X_train = vectorizer.fit_transform(X_train_text)

X_test = vectorizer.transform(X_test_text)

print("\nTF-IDF Conversion Completed!")

print("Training Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)
print("Vocabulary Size:", len(vectorizer.vocabulary_))


# Task 14 - Train Naive Bayes Model

model = MultinomialNB()

model.fit(X_train, y_train)

print("\nNaive Bayes Model Training Completed!")


# Task 15 - Predict Test Reviews

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Sentiment": y_test.map({
        0: "Negative",
        1: "Positive"
    }).to_numpy(),

    "Predicted Sentiment": pd.Series(y_pred).map({
        0: "Negative",
        1: "Positive"
    }).to_numpy()
})

print("\nPrediction Results:")
print(results.head(10))


# Task 16 - Evaluate Model

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Negative", "Positive"],
    zero_division=0
))


# Task 17 - Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("Naive Bayes - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.xticks([0, 1], ["Negative", "Positive"])
plt.yticks([0, 1], ["Negative", "Positive"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()


# Task 18 - Predict a New Review

my_review = "The product is easy to use and the quality is excellent"

review_numbers = vectorizer.transform([my_review])

prediction = model.predict(review_numbers)[0]

print("\nNew Review:", my_review)

if prediction == 1:
    print("Prediction: Positive Review")
else:
    print("Prediction: Negative Review")


# Task 19 - Test Multiple Reviews

sample_reviews = [
    "The battery is excellent and the phone works very well",
    "The product is broken and the quality is terrible",
    "Delivery was quick and I am happy with the purchase",
    "Very slow performance and poor design"
]

print("\nSample Review Predictions:")

for review in sample_reviews:

    review_vector = vectorizer.transform([review])

    pred = model.predict(review_vector)[0]

    label = "Positive" if pred == 1 else "Negative"

    print(label, "->", review)


# Final Conclusion

print("\nNaive Bayes Project Completed Successfully!")
