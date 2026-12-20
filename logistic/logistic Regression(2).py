# Converted from: logistic Regression(2).ipynb
# Jupyter Notebook -> Python script

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("Libraries imported successfully!")

data={'Hours':[1,2,3,4,5],
      'Pass':[0,0,0,1,1]}
df = pd.DataFrame(data)
df

X = df[["Hours"]]
y = df["Pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = LogisticRegression()

model.fit(X_train, y_train)

print("Model trained successfully!")

acurracy=accuracy_score(y_test,y_pred)
print("accuracy",acurracy)

y_pred = model.predict(X_test)
print("actual",y_test.values)

print("precision",precision_score(y_test,y_pred,average='micro'))
print("recall",recall_score(y_test,y_pred,average='micro'))

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

new_students = pd.DataFrame({
    "Hours": [3, 5, 7, 9]
})
predictions = model.predict(new_students)
probabilities = model.predict_proba(new_students)[:, 1]

new_students["Prediction"] = [
    "Pass" if p == 1 else "Fail" for p in predictions
]

new_students["Pass Probability"] = probabilities

new_students

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1-Score:", f1_score(y_test, y_pred, zero_division=0))

import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fail", "Pass"]
).plot(cmap="Blues")

plt.title("Student Pass/Fail Confusion Matrix")
plt.show()

hours = [2, 4, 6, 8, 10]

activity = pd.DataFrame({
    "Hours": hours
})
predictions = model.predict(activity)
probabilities = model.predict_proba(activity)[:, 1]
activity["Prediction"] = [
    "Pass" if p == 1 else "Fail"
    for p in predictions
]
activity["Pass Probability"] = probabilities
display(activity.round(3))
