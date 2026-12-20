# # Student Exercise: Diabetes Classification Using Decision Tree
#
# **Name:** ____________________  
# **Register Number:** ____________________
#
# ## Problem Statement
# A healthcare organization wants to build a Machine Learning model that predicts whether a person is likely to have diabetes based on medical measurements.
#
# Your task is to complete the project using a **Decision Tree Classifier**.
#
# - `0` – No Diabetes
# - `1` – Diabetes
#
# **Dataset:** `diabetes_classification_100_records.csv` (100 synthetic educational records).
#
# **Important:** This dataset is created only for classroom practice. It is not real patient data and must not be used for medical diagnosis or decisions.

# ## Task 1 – Import the Required Libraries
# Import the libraries required for data handling, visualization, model building and evaluation.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('darkgrid')
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.tree import plot_tree

# ## Task 2 – Upload and Load the Dataset
# Upload `diabetes_classification_100_records.csv` and load it into a DataFrame named `df`.

df=pd.read_csv('diabetes_classification_100_records.csv')
df

# ## Task 3 – Understand the Dataset
# 1. Display the first five records.
# 2. Display the number of rows and columns.
# 3. Display dataset information and data types.
# 4. Display the statistical summary.

df.head()
df.shape
df.info()
df.describe()

# ## Task 4 – Check Data Quality
# 1. Check for duplicate records.
# 2. Check for missing values in each column.
# 3. Check for zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI`.
# 4. Decide whether any cleaning is required and explain your decision in a Markdown cell.

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print(df.duplicated().sum())
print(df.isnull().sum())
print((df[cols] == 0).sum())

# ## Task 5 – Explore the Target Variable
# Count the records for each `Outcome` class and visualize the class distribution using a count plot.

sns.countplot(x='Outcome', data=df)
plt.show()

# ## Task 6 – Visualize Feature Relationships
# Create a correlation heatmap for the numerical columns. Add a suitable title.

y_corr = df.corr()
sns.heatmap(y_corr, annot=True)
plt.show()

# ## Task 7 – Separate Features and Target
# Create:
# - `X`: all input columns except `Outcome`.
# - `y`: the target column `Outcome`.
#
# Display the shapes of `X` and `y`.

x=df.drop('Outcome', axis=1)
y=df['Outcome']
x.shape, y.shape

# ## Task 8 – Split the Dataset
# Split the dataset into training and testing sets:
# - 80% training data
# - 20% testing data
# - Use `random_state=42` and `stratify=y`.
#
# Display the number of training and testing records.

np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y)
X_train.shape, X_test.shape

# ## Task 9 – Build and Train the Decision Tree Model
# Create a `DecisionTreeClassifier` using:
# - `criterion="gini"`
# - `max_depth=4`
# - `random_state=42`
#
# Train the model using the training data.

criterian="gini"
max_depth=4
random_state=42
model=DecisionTreeClassifier(criterion=criterian, max_depth=max_depth, random_state=random_state)
model.fit(X_train, y_train)

# ## Task 10 – Make Predictions
# Use the trained model to predict the outcomes for `X_test`. Create a DataFrame showing the actual and predicted outcomes.

x_pred=model.predict(X_test)
pd.DataFrame({'Actual':y_test, 'Predicted':x_pred})
y_pred=model.predict(X_test)
y_pred

# ## Task 11 – Evaluate Model Performance
# Calculate and display:
# - Accuracy
# - Precision
# - Recall
# - F1-score
#
# Also display the classification report. Use `zero_division=0` where appropriate.

zero_division=0
accuracy=accuracy_score(y_test, y_pred)
precision=precision_score(y_test, y_pred, zero_division=zero_division)
recall=recall_score(y_test, y_pred, zero_division=zero_division)
f1=f1_score(y_test, y_pred, zero_division=zero_division)
print(accuracy, precision, recall, f1)
print(classification_report(y_test, y_pred))

# ## Task 12 – Confusion Matrix
# Create and display a confusion matrix with the class labels `No Diabetes` and `Diabetes`. Add a suitable title.

x_pred=model.predict(X_test)
pd.DataFrame({'Actual':y_test, 'Predicted':x_pred})
y_pred=model.predict(X_test)
y_pred
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ## Task 13 – Visualize the Decision Tree
# Plot the trained decision tree. Display feature names and class names (`No Diabetes`, `Diabetes`). Use a readable figure size.

display=plot_tree(model, feature_names=x.columns, class_names=['No Diabetes', 'Diabetes'], filled=True)
plt.show()

# ## Task 14 – Predict for a New Patient
#
# Create a DataFrame for a new sample patient with the following values:
#
# | Feature | Value |
# |---|---:|
# | Pregnancies | 2 |
# | Glucose | 125 |
# | BloodPressure | 74 |
# | SkinThickness | 25 |
# | Insulin | 90 |
# | BMI | 28.5 |
# | DiabetesPedigreeFunction | 0.35 |
# | Age | 35 |
#
# Use your trained model to predict the outcome.
#
# Display one of the following:
# - **Diabetes (class 1)**
# - **No Diabetes (class 0)**
#
# This is only a model demonstration, not a health assessment.

create = pd.DataFrame({
    'Pregnancies': [2],
    'Glucose': [125],
    'BloodPressure': [74],
    'SkinThickness': [25],
    'Insulin': [90],
    'BMI': [28.5],
    'DiabetesPedigreeFunction': [0.35],
    'Age': [35]
})

# ## Project Completion Checklist
#
# - [ ] Completed Tasks 1–14
# - [ ] Ran all code cells without errors
# - [ ] Viewed the evaluation metrics
# - [ ] Generated the confusion matrix
# - [ ] Visualized the decision tree
# - [ ] Completed the new-patient prediction
